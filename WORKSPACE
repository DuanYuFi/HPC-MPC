# Copyright 2021 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

workspace(name = "gpu_mpc")

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# This release pins XLA 64bdcc53, LLVM 35f55f53 and StableHLO 24d1807a,
# including XLA's matching patches. Keep one LLVM ABI for all dialects.
http_archive(
    name = "spulib",
    patch_args = ["-p1"],
    patches = ["//bazel:spu-beaver-field-size.patch"],
    sha256 = "b70de453b58e78ec8e0a72ff7cec74536fa2fb0cf32094ad8ac7d2acd49d12b0",
    strip_prefix = "spu-0.9.3b0",
    urls = ["https://github.com/secretflow/spu/archive/refs/tags/0.9.3b0.tar.gz"],
)

load("@spulib//bazel:repositories.bzl", "spu_deps")

# GCC 13 no longer supplies uint64_t through EMP's transitive includes.
http_archive(
    name = "com_github_emptoolkit_emp_tool",
    sha256 = "b9ab2380312e78020346b5d2db3d0244c7bd8098cb50f8b3620532ef491808d0",
    strip_prefix = "emp-tool-0.2.5",
    urls = ["https://github.com/emp-toolkit/emp-tool/archive/refs/tags/0.2.5.tar.gz"],
    build_file = "@spulib//bazel:emp-tool.BUILD",
    patch_args = ["-p1"],
    patches = [
        "@spulib//bazel:patches/emp-tool.patch",
        "@spulib//bazel:patches/emp-tool-cmake.patch",
        "@spulib//bazel:patches/emp-tool-sse2neon.patch",
        "//bazel:emp-tool-stdint.patch",
    ],
)

spu_deps()

#
# yacl
# Warning: SPU relies on yacl to bring in common 3p libraries.
#          Please make sure yacl_deps are called right after spu_deps.
#
# BRPC's macOS sources need Objective-C++ even with the C++-only Bazel
# toolchain. Keep YACL's pinned archive and patches on both host platforms.
http_archive(
    name = "com_github_brpc_brpc",
    sha256 = "fe4eb10b4ca1a59e0f71086552b2d8897afd66df93b53c18ad83f6a93717cc2d",
    strip_prefix = "brpc-1.10.0",
    urls = ["https://github.com/apache/brpc/archive/refs/tags/1.10.0.tar.gz"],
    patch_args = ["-p1"],
    patches = [
        "@yacl//bazel:patches/brpc.patch",
        "@yacl//bazel:patches/brpc_m1.patch",
        "@yacl//bazel:patches/brpc_crypto.patch",
        "//bazel:brpc-macos.patch",
    ],
    patch_cmds = ["for f in src/butil/mac/*.mm src/butil/*.mm src/butil/threading/*.mm src/butil/strings/*.mm; do test ! -f \"$f\" || cp \"$f\" \"$f.cc\"; done"],
)

# Pair Darwin ar with ar flags rather than flags for Apple's libtool.
http_archive(
    name = "com_github_openssl_openssl",
    sha256 = "bedbb16955555f99b1a7b1ba90fc97879eb41025081be359ecd6a9fcbdf1c8d2",
    strip_prefix = "openssl-openssl-3.3.2",
    urls = ["https://github.com/openssl/openssl/archive/refs/tags/openssl-3.3.2.tar.gz"],
    build_file = "//bazel:openssl.BUILD",
)

load("@yacl//bazel:repositories.bzl", "yacl_deps")

yacl_deps()

load("@psi//bazel:repositories.bzl", "psi_deps")

psi_deps()

load("@rules_python//python:repositories.bzl", "py_repositories")

py_repositories()

load("@pybind11_bazel//:python_configure.bzl", "python_configure")

python_configure(
    name = "local_config_python",
    python_version = "3",
)

load(
    "@rules_foreign_cc//foreign_cc:repositories.bzl",
    "rules_foreign_cc_dependencies",
)

rules_foreign_cc_dependencies(
    register_built_tools = False,
    register_default_tools = False,
    register_preinstalled_tools = True,
)

load("@bazel_features//:deps.bzl", "bazel_features_deps")

bazel_features_deps()

load("@rules_cuda//cuda:repositories.bzl", "register_detected_cuda_toolchains", "rules_cuda_dependencies")

rules_cuda_dependencies()

register_detected_cuda_toolchains()

load("@xla//:workspace4.bzl", "xla_workspace4")

xla_workspace4()

load("@xla//:workspace3.bzl", "xla_workspace3")

xla_workspace3()

load("@xla//:workspace2.bzl", "xla_workspace2")

xla_workspace2()

load("@xla//:workspace1.bzl", "xla_workspace1")

xla_workspace1()

load("@xla//:workspace0.bzl", "xla_workspace0")

xla_workspace0()

load("@rules_proto_grpc//:repositories.bzl", "rules_proto_grpc_repos", "rules_proto_grpc_toolchains")

rules_proto_grpc_toolchains()

rules_proto_grpc_repos()

#
# boost
#
load("@com_github_nelhage_rules_boost//:boost/boost.bzl", "boost_deps")

boost_deps()
