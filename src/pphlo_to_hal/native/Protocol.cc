#include "src/pphlo_to_hal/native/Protocol.h"

#include <set>
#include <stdexcept>

#include "src/pphlo_to_hal/native/Dialect.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;
namespace gpu_mpc {
namespace {
using llvm::StringRef;
using llvm::json::Object;
struct Builtin {
  const char *kernel, *semantic, *inputs, *outputs;
  bool required;
};
constexpr Builtin builtins[] = {
#define KERNEL(name, semantic, inputs, outputs, required)                      \
  {#name, semantic, inputs, outputs, required},
#include "src/pphlo_to_hal/native/Kernels.def"
#undef KERNEL
};
constexpr char defaultProfile[] =
#include "src/pphlo_to_hal/protocols/DefaultProfile.inc"
    ;

void require(bool valid, const llvm::Twine &message) {
  if (!valid)
    throw std::runtime_error(("protocol: " + message).str());
}
std::string stringField(const Object &o, StringRef field) {
  auto text = o.getString(field);
  require(text.has_value(), "expected string field " + field);
  return text->str();
}
} // namespace

char representation(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return '?';
  Attribute attr = tensor.getEncoding();
  if (!attr)
    return 'P';
  if (isa<hal::ArithmeticAttr>(attr))
    return 'A';
  if (isa<hal::BinaryAttr>(attr))
    return 'B';
  return '?';
}
RankedTensorType withRep(RankedTensorType type, char rep) {
  Attribute encoding;
  if (rep == 'A')
    encoding = hal::ArithmeticAttr::get(type.getContext());
  else if (rep == 'B')
    encoding = hal::BinaryAttr::get(type.getContext());
  else if (rep != 'P')
    throw std::runtime_error("unknown tensor representation");
  return RankedTensorType::get(type.getShape(), type.getElementType(),
                               encoding);
}
std::string spelling(Type type) {
  std::string result;
  llvm::raw_string_ostream os(result);
  type.print(os);
  return os.str();
}
namespace {
// Upper bound on significant bits in the FM64 representation. Signed values
// can be sign-extended and fixed-point values are scaled ring integers.
unsigned bitWidth(Value v, DenseMap<Value, unsigned> &memo) {
  auto it = memo.find(v);
  if (it != memo.end())
    return it->second;
  auto type = dyn_cast<RankedTensorType>(v.getType());
  if (!type)
    return 64;
  Operation *op = v.getDefiningOp();
  if (!op) {
    auto *parent = cast<BlockArgument>(v).getOwner()->getParentOp();
    return parent->getName().getStringRef() == "func.func" &&
                   type.getElementType().isInteger(1)
               ? 1
               : 64;
  }
  auto width = [&](unsigned i) { return bitWidth(op->getOperand(i), memo); };
  auto infer = [&]() -> unsigned {
    StringRef name = op->getName().stripDialect();
    if (auto c = dyn_cast<hal::Constant>(op)) {
      if (auto ints = dyn_cast<DenseIntElementsAttr>(c.getValue())) {
        auto elem = cast<IntegerType>(type.getElementType());
        unsigned bound = 0;
        for (auto n : ints.getValues<APInt>()) {
          if (!elem.isUnsigned() && n.getBitWidth() > 1 && n.isNegative())
            return 64;
          bound = std::max(bound, n.getActiveBits());
          if (ints.isSplat())
            break;
        }
        return bound;
      }
      return 64;
    }
    if (auto call = dyn_cast<hal::ProtocolCall>(op)) {
      name = call.getSemantic();
      if (name.starts_with("pphlo.") && type.getElementType().isInteger(1))
        return 1;
    }
    if (auto pub = dyn_cast<hal::PublicOp>(op))
      name = pub.getSemantic();
    if (llvm::is_contained(ArrayRef<StringRef>{"a2b", "b2a", "p2a", "a2p",
                                               "bitcast", "reshape",
                                               "broadcast_to", "transpose",
                                               "reverse", "slice"},
                           name))
      return width(0);
    if (name == "and_bb" || name == "and_bp" || name == "ring.and")
      return std::min(width(0), width(1));
    if (name == "xor_bb" || name == "xor_bp" || name == "ring.xor")
      return std::max(width(0), width(1));
    if (name == "one_hot_a" || name == "equal_aa" || name == "msb_a2b" || name == "ring.equal" ||
        name == "ring.msb")
      return 1;
    if (name == "add_aa" || name == "add_ap" || name == "ring.add") {
      unsigned a = width(0), b = width(1);
      return a && b ? std::min(64U, std::max(a, b) + 1) : std::max(a, b);
    }
    if (name == "mul_aa" || name == "mul_ap" || name == "mul_a1b" ||
        name == "ring.mul") {
      unsigned a = width(0), b = width(1);
      if (!a || !b)
        return 0;
      return std::min(a, b) == 1 ? std::max(a, b) : std::min(64U, a + b);
    }
    if (name == "rshift_b" || name == "ring.rshift" || name == "lshift_b" ||
        name == "ring.lshift") {
      bool right = name == "rshift_b" || name == "ring.rshift";
      if (op->getNumOperands() == 2)
        if (auto c = op->getOperand(1).getDefiningOp<hal::Constant>())
          if (auto count = dyn_cast<DenseIntElementsAttr>(c.getValue());
              count && count.isSplat()) {
            auto n = count.getSplatValue<APInt>().getLimitedValue(64);
            unsigned input = width(0);
            if (n < 64)
              return right ? (n >= input ? 0 : input - n)
                           : std::min<uint64_t>(64, input + n);
          }
      return right ? width(0) : 64;
    }
    if (name == "pad" || name == "concatenate") {
      unsigned result = 0;
      for (Value x : op->getOperands())
        result = std::max(result, bitWidth(x, memo));
      return result;
    }
    // A logical i1 result alone is not proof that the raw FM64 value is a bit.
    return 64;
  };
  unsigned result = infer();
  memo[v] = result;
  return result;
}
} // namespace
bool provenBit(Value v) {
  DenseMap<Value, unsigned> widths;
  return bitWidth(v, widths) <= 1;
}
bool Capability::accepts(ValueRange args, DictionaryAttr attrs,
                         StringRef convertedInputs) const {
  if (!convertedInputs.empty() && convertedInputs != inputs)
    return false;
  if (args.size() != inputs.size())
    return false;
  for (size_t i = 0; i < args.size(); ++i) {
    auto t = dyn_cast<RankedTensorType>(args[i].getType());
    if (!t || (convertedInputs.empty() && representation(t) != inputs[i]))
      return false;
    if (!dtypes.empty() && dtypes[i] != "*" &&
        dtypes[i] != spelling(t.getElementType()))
      return false;
    if (!shapes.empty()) {
      if (shapes[i].size() != t.getRank())
        return false;
      for (size_t d = 0; d < shapes[i].size(); ++d)
        if (shapes[i][d] != -1 && shapes[i][d] != t.getDimSize(d))
          return false;
    }
  }
  for (unsigned index : oneBit)
    if (!provenBit(args[index]))
      return false;
  for (const auto &[name, text] : attributes) {
    Attribute actual = attrs ? attrs.get(name) : Attribute();
    if (!actual)
      return false;
    std::string value;
    llvm::raw_string_ostream os(value);
    actual.print(os);
    if (os.str() != text)
      return false;
  }
  return true;
}
Protocol Protocol::load(StringRef path) {
  std::string data;
  if (path.empty())
    data = defaultProfile;
  else {
    auto buf = llvm::MemoryBuffer::getFile(path);
    if (!buf)
      throw std::runtime_error(path.str() + ": " + buf.getError().message());
    data = (*buf)->getBuffer().str();
  }
  auto parsed = llvm::json::parse(data);
  if (!parsed)
    throw std::runtime_error("protocol JSON: " +
                             llvm::toString(parsed.takeError()));
  auto *root = parsed->getAsObject();
  require(root && root->getInteger("version") == 1, "expected version 1");
  Protocol result;
  result.name = stringField(*root, "name");
  require(!result.name.empty(), "missing protocol name");
  auto *kernels = root->getArray("kernels");
  require(kernels, "expected kernels array");
  std::set<std::string> names;
  for (auto &entry : *kernels) {
    auto *object = entry.getAsObject();
    require(object, "expected kernel object");
    for (auto &item : *object)
      require(llvm::is_contained(
                  ArrayRef<StringRef>{"kernel", "semantic", "inputs", "outputs",
                                      "one_bit", "dtypes", "shapes", "attrs"},
                  StringRef(item.first)),
              "unknown kernel field " + StringRef(item.first));
    Capability c;
    c.kernel = stringField(*object, "kernel");
    c.semantic = stringField(*object, "semantic");
    c.inputs = stringField(*object, "inputs");
    c.outputs = stringField(*object, "outputs");
    require(!c.kernel.empty() && !c.semantic.empty() &&
                names.insert(c.kernel).second,
            "empty or duplicate kernel " + c.kernel);
    require(c.inputs.find_first_not_of("PAB") == std::string::npos &&
                c.outputs.find_first_not_of("PAB") == std::string::npos,
            "invalid signature for " + c.kernel);
    for (auto field : {"one_bit", "dtypes", "shapes"})
      require(!object->get(field) || object->getArray(field),
              "expected array for " + StringRef(field));
    if (auto *list = object->getArray("one_bit"))
      for (auto &v : *list) {
        auto n = v.getAsInteger();
        require(n && *n >= 0 && size_t(*n) < c.inputs.size(),
                "invalid one_bit for " + c.kernel);
        c.oneBit.push_back(*n);
      }
    if (auto *list = object->getArray("dtypes")) {
      require(list->size() == c.inputs.size(), "dtypes arity for " + c.kernel);
      for (auto &v : *list) {
        require(v.getAsString().has_value(), "expected dtype string");
        c.dtypes.push_back(v.getAsString()->str());
      }
    }
    if (auto *list = object->getArray("shapes")) {
      require(list->size() == c.inputs.size(), "shapes arity for " + c.kernel);
      for (auto &v : *list) {
        auto *dims = v.getAsArray();
        require(dims, "expected shape array");
        auto &shape = c.shapes.emplace_back();
        for (auto &d : *dims) {
          auto n = d.getAsInteger();
          require(n && *n >= -1, "invalid shape dimension");
          shape.push_back(*n);
        }
      }
    }
    require(!object->get("attrs") || object->getObject("attrs"),
            "attrs must be an object");
    if (auto *attrs = object->getObject("attrs"))
      for (auto &kv : *attrs) {
        require(kv.second.getAsString().has_value(),
                "expected MLIR attribute spelling");
        c.attributes.emplace(StringRef(kv.first).str(),
                             kv.second.getAsString()->str());
      }
    for (auto &def : builtins)
      if (c.kernel == def.kernel) {
        c.standard = true;
        require(c.semantic == def.semantic && c.inputs == def.inputs &&
                    c.outputs == def.outputs,
                "invalid signature for " + c.kernel);
        if (def.required)
          require(c.shapes.empty() && c.attributes.empty() &&
                      c.dtypes.empty() && c.oneBit.empty(),
                  "restricted mandatory kernel " + c.kernel);
      }
    if (c.kernel == "mul_a1b")
      require(llvm::is_contained(c.oneBit, 1u),
              "mul_a1b requires one_bit on operand 1");
    if (!c.standard) {
      require(StringRef(c.semantic).starts_with("pphlo.") ||
                  StringRef(c.semantic).starts_with("ring."),
              "unknown semantic namespace for " + c.kernel);
      if (StringRef(c.semantic).starts_with("ring.")) {
        const Builtin *contract = nullptr;
        for (const auto &def : builtins)
          if (c.semantic == def.semantic) {
            contract = &def;
            break;
          }
        require(contract &&
                    c.inputs.size() == StringRef(contract->inputs).size() &&
                    c.outputs.size() == 1,
                "unknown ring semantic or invalid arity for " + c.kernel);
        require(c.inputs.find_first_of("AB") == std::string::npos ||
                    c.outputs != "P",
                "secret ring operation cannot produce a public tensor");
      }
      require(!llvm::is_contained(ArrayRef<StringRef>{"public",
                                                      "constant",
                                                      "reshape",
                                                      "slice",
                                                      "pad",
                                                      "reverse",
                                                      "iota",
                                                      "broadcast_to",
                                                      "transpose",
                                                      "permute",
                                                      "yield",
                                                      "real",
                                                      "imag",
                                                      "complex",
                                                      "bitcast",
                                                      "concatenate",
                                                      "public_sort1d",
                                                      "public_topk_1d",
                                                      "get_boolean_value",
                                                      "rng_uniform",
                                                      "protocol_call",
                                                      "dbg_print"},
                                  StringRef(c.kernel)),
              "reserved HAL instruction name " + c.kernel);
    }
    result.capabilities.push_back(std::move(c));
  }
  for (auto &def : builtins)
    if (def.required)
      require(names.count(def.kernel),
              StringRef("missing required kernel ") + def.kernel);
  return result;
}
const Capability *Protocol::find(StringRef semantic, ValueRange args,
                                 DictionaryAttr attrs,
                                 ArrayRef<RankedTensorType> results,
                                 StringRef convertedInputs) const {
  for (auto &c : llvm::reverse(capabilities)) {
    if (semantic != c.semantic || !c.accepts(args, attrs, convertedInputs))
      continue;
    if ((semantic.starts_with("pphlo.") || !results.empty()) &&
        (results.size() != c.outputs.size() ||
         !llvm::all_of(llvm::zip(results, c.outputs), [](auto item) {
           return (representation(std::get<0>(item)) == 'P') ==
                  (std::get<1>(item) == 'P');
         })))
      continue;
    return &c;
  }
  return nullptr;
}
const Capability *Protocol::named(StringRef kernel) const {
  for (auto &c : capabilities)
    if (kernel == c.kernel)
      return &c;
  return nullptr;
}
} // namespace gpu_mpc
