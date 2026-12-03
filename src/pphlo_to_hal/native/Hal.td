include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

def HalDialect : Dialect {
  let name = "hal";
  let cppNamespace = "::gpu_mpc::hal";
  let useDefaultAttributePrinterParser = 1;
}
def Arithmetic : AttrDef<HalDialect, "Arithmetic"> { let mnemonic = "A"; }
def Binary : AttrDef<HalDialect, "Binary"> { let mnemonic = "B"; }

class Unary<string name> : Op<HalDialect, name> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$output);
}
class BinaryOp<string name> : Op<HalDialect, name> {
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs);
  let results = (outs AnyRankedTensor:$output);
}
def A2B : Unary<"a2b">;
def B2A : Unary<"b2a">;
def P2A : Unary<"p2a">;
def A2P : Unary<"a2p">;
def AddAA : BinaryOp<"add_aa">;
def MulAA : BinaryOp<"mul_aa">;
def AndBB : BinaryOp<"and_bb">;
def XorBB : BinaryOp<"xor_bb">;
def MulA1B : BinaryOp<"mul_a1b">;
def AddAP : BinaryOp<"add_ap">;
def MulAP : BinaryOp<"mul_ap">;
def RoundDivPP : BinaryOp<"round_div_pp">;
def AndBP : BinaryOp<"and_bp">;
def XorBP : BinaryOp<"xor_bp">;
def EqualAA : BinaryOp<"equal_aa">;
def RsqrtFactorsB : Unary<"rsqrt_factors_b">;
def MsbA2B : Unary<"msb_a2b">;
def MatmulAA : BinaryOp<"matmul_aa">;
def MatmulAP : BinaryOp<"matmul_ap">;
def GeluA : Unary<"gelu_a">;
def GeluBoltSharedA : Unary<"gelu_bolt_shared_a">;
def GeluPumaA : Unary<"gelu_puma_a">;
def GeluPumaSharedA : Unary<"gelu_puma_shared_a">;
def TruncA : Unary<"trunc_a">;
def LShiftB : BinaryOp<"lshift_b">;
def RShiftB : BinaryOp<"rshift_b">;
def ARShiftB : BinaryOp<"arshift_b">;
def ProtocolCall : Op<HalDialect,"protocol_call"> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs, StrAttr:$kernel,
      StrAttr:$semantic, StrAttr:$signature, DictionaryAttr:$source_attrs);
  let results = (outs Variadic<AnyRankedTensor>:$outputs);
  let regions = (region VariadicRegion<AnyRegion>:$callbacks);
}
def Constant : Op<HalDialect,"constant"> {
  let arguments = (ins ElementsAttr:$value);
  let results = (outs AnyRankedTensor:$output);
}
def Reshape : Unary<"reshape">;
def Bitcast : Unary<"bitcast">;
def Broadcast : Unary<"broadcast_to">;
def Slice : Unary<"slice">;
def Transpose : Unary<"transpose">;
def Reverse : Unary<"reverse">;
def Concatenate : Op<HalDialect,"concatenate"> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs);
  let results = (outs AnyRankedTensor:$output);
}
def Pad : BinaryOp<"pad">;
def Iota : Op<HalDialect,"iota"> { let results = (outs AnyRankedTensor:$output); }
def PublicOp : Op<HalDialect,"public"> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs, StrAttr:$semantic);
  let results = (outs AnyRankedTensor:$output);
}

def DbgPrint : Op<HalDialect, "dbg_print"> { let arguments = (ins AnyRankedTensor:$input); }
def GetBoolean : Op<HalDialect, "get_boolean_value"> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs I1:$output);
}
def Real : Unary<"real">;
def Imag : Unary<"imag">;
def Complex : BinaryOp<"complex">;
def RngUniform : BinaryOp<"rng_uniform">;
class Callback<string name> : Op<HalDialect,name,[SingleBlock]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs);
  let results = (outs Variadic<AnyRankedTensor>:$outputs);
  let regions = (region AnyRegion:$body);
}
def Permute : Callback<"permute">;
def PublicSort : Callback<"public_sort1d">;
def HalYield : Op<HalDialect,"yield",[Terminator]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$values);
}
def PublicTopK : Op<HalDialect,"public_topk_1d"> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs Variadic<AnyRankedTensor>:$outputs);
}
def OneHotA : Op<HalDialect, "one_hot_a"> {
  let arguments = (ins AnyRankedTensor:$ids, I64Attr:$depth);
  let results = (outs AnyRankedTensor:$output);
}
def OramAA : BinaryOp<"oram_read_aa">;
def OramAP : BinaryOp<"oram_read_ap">;
