# The passes have a .td of their own, so that editing one regenerates only
# Passes.h.inc. Targets that depend on MLIRDhirDialectIncGen get it too.
set(LLVM_TARGET_DEFINITIONS passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Dhir)
add_public_tablegen_target(MLIRDhirPassesIncGen)

set(LLVM_TARGET_DEFINITIONS dhir.td)
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=dhir)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=dhir)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
mlir_tablegen(Types.h.inc -gen-typedef-decls)
mlir_tablegen(Types.cpp.inc -gen-typedef-defs)
add_public_tablegen_target(MLIRDhirDialectIncGen)
add_dependencies(MLIRDhirDialectIncGen MLIRDhirPassesIncGen)
