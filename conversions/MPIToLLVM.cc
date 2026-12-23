//===- MPIToLLVM.cpp - MPI to LLVM dialect conversion ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//
// Copyright (C) by Argonne National Laboratory
//    See COPYRIGHT in top-level directory
//    of MPICH source repository.
//

#include "mlir/Conversion/MPIToLLVM/MPIToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Transforms/DialectConversion.h"
#include <limits>
#include <memory>





using namespace mlir;

namespace {

template <typename Op, typename... Args>
static Op getOrDefineGlobal(ModuleOp &moduleOp, const Location loc,
                            ConversionPatternRewriter &rewriter, StringRef name,
                            Args &&...args) {
  Op ret;
  if (!(ret = moduleOp.lookupSymbol<Op>(name))) {
    ConversionPatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());
    ret = rewriter.template create<Op>(loc, std::forward<Args>(args)...);
  }
  return ret;
}

static LLVM::LLVMFuncOp getOrDefineFunction(ModuleOp &moduleOp,
                                            const Location loc,
                                            ConversionPatternRewriter &rewriter,
                                            StringRef name,
                                            LLVM::LLVMFunctionType type) {
  return getOrDefineGlobal<LLVM::LLVMFuncOp>(
      moduleOp, loc, rewriter, name, name, type, LLVM::Linkage::External);
}

// A raw pointer and element count can only describe a contiguous memref.
// Unknown layouts/strides are rejected: assuming contiguity here would turn a
// legal dynamic view into a silent wrong-data transfer.
static bool isProvablyContiguous(MemRefType type) {
  // Identity layout is canonical contiguous row-major dense storage.
  if (type.getLayout().isIdentity())
    return true;

  int64_t offset;
  SmallVector<int64_t, 4> strides;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return false;

  int64_t expectedStride = 1;
  for (int i = static_cast<int>(strides.size()) - 1; i >= 0; --i) {
    int64_t dim = type.getDimSize(i);
    int64_t stride = strides[i];

    if (dim == 0)
      return true;

    // A unit-extent dimension is addressed once, so its stride is irrelevant.
    if (dim != 1 &&
        (stride == ShapedType::kDynamic ||
         expectedStride == ShapedType::kDynamic ||
         stride != expectedStride))
      return false;

    if (dim == ShapedType::kDynamic || expectedStride == ShapedType::kDynamic) {
      expectedStride = ShapedType::kDynamic;
    } else {
      if (dim > 0 && expectedStride > std::numeric_limits<int64_t>::max() / dim)
        return false;
      expectedStride *= dim;
    }
  }
  return true;
}

FailureOr<std::pair<Value, Value>> getRawPtrAndSize(
    const Location loc, ConversionPatternRewriter &rewriter,
    Value originalMemRef, Value memRef, Type elType) {

  auto memRefType = dyn_cast<MemRefType>(originalMemRef.getType());
  if (memRefType) {
    // MPI transfer of non-contiguous or layout-unknown buffers is not supported.
    if (!isProvablyContiguous(memRefType)) {
      mlir::emitError(loc)
          << "cannot lower an MPI transfer whose contiguity is not proven: "
          << memRefType
          << ": raw pointer & element count can't describe strided";
      return failure();
    }
  }

  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  Type i32Type = rewriter.getI32Type();

  // Use MLIR's MemRefDescriptor abstraction
  MemRefDescriptor desc(memRef);
  Value dataPtr = desc.alignedPtr(rewriter, loc);
  Value offset = desc.offset(rewriter, loc);
  Value resPtr =
      rewriter.create<LLVM::GEPOp>(loc, ptrType, elType, dataPtr, offset);

  Value size;
  if (memRefType && memRefType.hasStaticShape()) {
    // 1. Static shape: compute count at compile time, emit single constant
    int64_t numElements = memRefType.getNumElements();
    if (numElements > std::numeric_limits<int32_t>::max())
    {
      mlir::emitError(loc)
          << "MPI transfer element count exceeds the signed 32-bit count limit";
      return failure();
    }
    size = rewriter.create<LLVM::ConstantOp>(
        loc, i32Type,
        rewriter.getI32IntegerAttr(static_cast<int32_t>(numElements)));
  } else {
    // 2. Dynamic shape / fallback: extract from descriptor using MemRefDescriptor helper
    // TODO: emit a runtime overflow guard before narrowing the dynamic product
    // to MPI's signed 32-bit count parameter.
    auto structType = dyn_cast<LLVM::LLVMStructType>(memRef.getType());
    if (structType && structType.getBody().size() > 3) {
      auto sizesArrayType = cast<LLVM::LLVMArrayType>(structType.getBody()[3]);
      unsigned rank = sizesArrayType.getNumElements();

      size = desc.size(rewriter, loc, 0);
      for (unsigned k = 1; k < rank; ++k) {
        Value dimSize = desc.size(rewriter, loc, k);
        size = rewriter.create<LLVM::MulOp>(loc, size, dimSize);
      }
      size = rewriter.create<LLVM::TruncOp>(loc, i32Type, size);
    } else {
      size = rewriter.create<LLVM::ConstantOp>(
          loc, i32Type, rewriter.getI32IntegerAttr(1));
    }
  }
  return std::make_pair(resPtr, size);
}

/// When lowering the mpi dialect to functions calls certain details
/// differ between various MPI implementations. This class will provide
/// these in a generic way, depending on the MPI implementation that got
/// selected by the DLTI attribute on the module.
class MPIImplTraits {
  ModuleOp &moduleOp;

public:
  /// Instantiate a new MPIImplTraits object according to the DLTI attribute
  /// on the given module. Default to MPICH if no attribute is present or
  /// the value is unknown.
  static std::unique_ptr<MPIImplTraits> get(ModuleOp &moduleOp);

  explicit MPIImplTraits(ModuleOp &moduleOp) : moduleOp(moduleOp) {}

  virtual ~MPIImplTraits() = default;

  ModuleOp &getModuleOp() { return moduleOp; }

  /// Gets or creates MPI_COMM_WORLD as a Value.
  /// Different MPI implementations have different communicator types.
  /// Using i64 as a portable, intermediate type.
  /// Appropriate cast needs to take place before calling MPI functions.
  virtual Value getCommWorld(const Location loc,
                             ConversionPatternRewriter &rewriter) = 0;

  /// Type converter provides i64 type for communicator type.
  /// Converts to native type, which might be ptr or int or whatever.
  virtual Value castComm(const Location loc,
                         ConversionPatternRewriter &rewriter, Value comm) = 0;

  /// Get the MPI_STATUS_IGNORE value (typically a pointer type).
  virtual intptr_t getStatusIgnore() = 0;

  /// Get the MPI_IN_PLACE value (void *).
  virtual void *getInPlace() = 0;

  /// Gets or creates an MPI datatype as a value which corresponds to the given
  /// type.
  virtual Value getDataType(const Location loc,
                            ConversionPatternRewriter &rewriter, Type type) = 0;

  /// Gets or creates an MPI_Op value which corresponds to the given
  /// enum value.
  virtual Value getMPIOp(const Location loc,
                         ConversionPatternRewriter &rewriter,
                         mlir::mpi::MPI_ReductionOpEnum opAttr) = 0;
};

//===----------------------------------------------------------------------===//
// Implementation details for MPICH ABI compatible MPI implementations
//===----------------------------------------------------------------------===//

class MPICHImplTraits : public MPIImplTraits {
  static constexpr int MPI_FLOAT = 0x4c00040a;
  static constexpr int MPI_DOUBLE = 0x4c00080b;
  static constexpr int MPI_INT8_T = 0x4c000137;
  static constexpr int MPI_INT16_T = 0x4c000238;
  static constexpr int MPI_INT32_T = 0x4c000439;
  static constexpr int MPI_INT64_T = 0x4c00083a;
  static constexpr int MPI_UINT8_T = 0x4c00013b;
  static constexpr int MPI_UINT16_T = 0x4c00023c;
  static constexpr int MPI_UINT32_T = 0x4c00043d;
  static constexpr int MPI_UINT64_T = 0x4c00083e;
  static constexpr int MPI_MAX = 0x58000001;
  static constexpr int MPI_MIN = 0x58000002;
  static constexpr int MPI_SUM = 0x58000003;
  static constexpr int MPI_PROD = 0x58000004;
  static constexpr int MPI_LAND = 0x58000005;
  static constexpr int MPI_BAND = 0x58000006;
  static constexpr int MPI_LOR = 0x58000007;
  static constexpr int MPI_BOR = 0x58000008;
  static constexpr int MPI_LXOR = 0x58000009;
  static constexpr int MPI_BXOR = 0x5800000a;
  static constexpr int MPI_MINLOC = 0x5800000b;
  static constexpr int MPI_MAXLOC = 0x5800000c;
  static constexpr int MPI_REPLACE = 0x5800000d;
  static constexpr int MPI_NO_OP = 0x5800000e;

public:
  using MPIImplTraits::MPIImplTraits;

  ~MPICHImplTraits() override = default;

  Value getCommWorld(const Location loc,
                     ConversionPatternRewriter &rewriter) override {
    static constexpr int MPI_COMM_WORLD = 0x44000000;
    return rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(),
                                             MPI_COMM_WORLD);
  }

  Value castComm(const Location loc, ConversionPatternRewriter &rewriter,
                 Value comm) override {
    return rewriter.create<LLVM::TruncOp>(loc, rewriter.getI32Type(), comm);
  }

  intptr_t getStatusIgnore() override { return 1; }

  void *getInPlace() override { return reinterpret_cast<void *>(-1); }

  Value getDataType(const Location loc, ConversionPatternRewriter &rewriter,
                    Type type) override {
    int32_t mtype = 0;
    if (type.isF32())
      mtype = MPI_FLOAT;
    else if (type.isF64())
      mtype = MPI_DOUBLE;
    else if (type.isInteger(64) && !type.isUnsignedInteger())
      mtype = MPI_INT64_T;
    else if (type.isInteger(64))
      mtype = MPI_UINT64_T;
    else if (type.isInteger(32) && !type.isUnsignedInteger())
      mtype = MPI_INT32_T;
    else if (type.isInteger(32))
      mtype = MPI_UINT32_T;
    else if (type.isInteger(16) && !type.isUnsignedInteger())
      mtype = MPI_INT16_T;
    else if (type.isInteger(16))
      mtype = MPI_UINT16_T;
    else if (type.isInteger(8) && !type.isUnsignedInteger())
      mtype = MPI_INT8_T;
    else if (type.isInteger(8))
      mtype = MPI_UINT8_T;
    else
      assert(false && "unsupported type");
    return rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(), mtype);
  }

  Value getMPIOp(const Location loc, ConversionPatternRewriter &rewriter,
                 mpi::MPI_ReductionOpEnum opAttr) override {
    int32_t op = MPI_NO_OP;
    switch (opAttr) {
    case mpi::MPI_ReductionOpEnum::MPI_OP_NULL:
      op = MPI_NO_OP;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAX:
      op = MPI_MAX;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MIN:
      op = MPI_MIN;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_SUM:
      op = MPI_SUM;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_PROD:
      op = MPI_PROD;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LAND:
      op = MPI_LAND;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BAND:
      op = MPI_BAND;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LOR:
      op = MPI_LOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BOR:
      op = MPI_BOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LXOR:
      op = MPI_LXOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BXOR:
      op = MPI_BXOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MINLOC:
      op = MPI_MINLOC;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAXLOC:
      op = MPI_MAXLOC;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_REPLACE:
      op = MPI_REPLACE;
      break;
    }
    return rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(), op);
  }
};

//===----------------------------------------------------------------------===//
// Implementation details for OpenMPI
//===----------------------------------------------------------------------===//
class OMPIImplTraits : public MPIImplTraits {
  LLVM::GlobalOp getOrDefineExternalStruct(const Location loc,
                                           ConversionPatternRewriter &rewriter,
                                           StringRef name,
                                           LLVM::LLVMStructType type) {

    return getOrDefineGlobal<LLVM::GlobalOp>(
        getModuleOp(), loc, rewriter, name, type, /*isConstant=*/false,
        LLVM::Linkage::External, name,
        /*value=*/Attribute(), /*alignment=*/0, 0);
  }

public:
  using MPIImplTraits::MPIImplTraits;

  ~OMPIImplTraits() override = default;

  Value getCommWorld(const Location loc,
                     ConversionPatternRewriter &rewriter) override {
    auto context = rewriter.getContext();
    // get external opaque struct pointer type
    auto commStructT =
        LLVM::LLVMStructType::getOpaque("ompi_communicator_t", context);
    StringRef name = "ompi_mpi_comm_world";

    // make sure global op definition exists
    getOrDefineExternalStruct(loc, rewriter, name, commStructT);

    // get address of symbol
    auto comm = rewriter.create<LLVM::AddressOfOp>(
        loc, LLVM::LLVMPointerType::get(context),
        SymbolRefAttr::get(context, name));
    return rewriter.create<LLVM::PtrToIntOp>(loc, rewriter.getI64Type(), comm);
  }

  Value castComm(const Location loc, ConversionPatternRewriter &rewriter,
                 Value comm) override {
    return rewriter.create<LLVM::IntToPtrOp>(
        loc, LLVM::LLVMPointerType::get(rewriter.getContext()), comm);
  }

  intptr_t getStatusIgnore() override { return 0; }

  void *getInPlace() override { return reinterpret_cast<void *>(1); }

  Value getDataType(const Location loc, ConversionPatternRewriter &rewriter,
                    Type type) override {
    StringRef mtype;
    if (type.isF32())
      mtype = "ompi_mpi_float";
    else if (type.isF64())
      mtype = "ompi_mpi_double";
    else if (type.isInteger(64) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int64_t";
    else if (type.isInteger(64))
      mtype = "ompi_mpi_uint64_t";
    else if (type.isInteger(32) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int32_t";
    else if (type.isInteger(32))
      mtype = "ompi_mpi_uint32_t";
    else if (type.isInteger(16) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int16_t";
    else if (type.isInteger(16))
      mtype = "ompi_mpi_uint16_t";
    else if (type.isInteger(8) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int8_t";
    else if (type.isInteger(8))
      mtype = "ompi_mpi_uint8_t";
    else
      assert(false && "unsupported type");

    auto context = rewriter.getContext();
    // get external opaque struct pointer type
    auto typeStructT =
        LLVM::LLVMStructType::getOpaque("ompi_predefined_datatype_t", context);
    // make sure global op definition exists
    getOrDefineExternalStruct(loc, rewriter, mtype, typeStructT);
    // get address of symbol
    return rewriter.create<LLVM::AddressOfOp>(
        loc, LLVM::LLVMPointerType::get(context),
        SymbolRefAttr::get(context, mtype));
  }

  Value getMPIOp(const Location loc, ConversionPatternRewriter &rewriter,
                 mpi::MPI_ReductionOpEnum opAttr) override {
    StringRef op;
    switch (opAttr) {
    case mpi::MPI_ReductionOpEnum::MPI_OP_NULL:
      op = "ompi_mpi_op_no_op";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAX:
      op = "ompi_mpi_op_max";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MIN:
      op = "ompi_mpi_op_min";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_SUM:
      op = "ompi_mpi_op_sum";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_PROD:
      op = "ompi_mpi_op_prod";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LAND:
      op = "ompi_mpi_op_land";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BAND:
      op = "ompi_mpi_op_band";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LOR:
      op = "ompi_mpi_op_lor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BOR:
      op = "ompi_mpi_op_bor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LXOR:
      op = "ompi_mpi_op_lxor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BXOR:
      op = "ompi_mpi_op_bxor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MINLOC:
      op = "ompi_mpi_op_minloc";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAXLOC:
      op = "ompi_mpi_op_maxloc";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_REPLACE:
      op = "ompi_mpi_op_replace";
      break;
    }
    auto context = rewriter.getContext();
    // get external opaque struct pointer type
    auto opStructT =
        LLVM::LLVMStructType::getOpaque("ompi_predefined_op_t", context);
    // make sure global op definition exists
    getOrDefineExternalStruct(loc, rewriter, op, opStructT);
    // get address of symbol
    return rewriter.create<LLVM::AddressOfOp>(
        loc, LLVM::LLVMPointerType::get(context),
        SymbolRefAttr::get(context, op));
  }
};

std::unique_ptr<MPIImplTraits> MPIImplTraits::get(ModuleOp &moduleOp) {
  // Don't emit a hard diagnostic when the attribute is absent: a module that
  // only carries dhir.target_devices (no top-level "MPI:Implementation" DLTI
  // entry) is still valid and is exactly what the DHIR frontend produces.  The
  // failure path below already defaults to MPICH, so a missing attribute must
  // not fail the whole lowering.
  auto attr = dlti::query(*&moduleOp, {"MPI:Implementation"}, false);
  if (failed(attr))
    return std::make_unique<MPICHImplTraits>(moduleOp);
  auto strAttr = dyn_cast<StringAttr>(attr.value());
  if (strAttr && strAttr.getValue() == "OpenMPI")
    return std::make_unique<OMPIImplTraits>(moduleOp);
  if (!strAttr || strAttr.getValue() != "MPICH")
    moduleOp.emitWarning() << "Unknown \"MPI:Implementation\" value in DLTI ("
                           << strAttr.getValue() << "), defaulting to MPICH";
  return std::make_unique<MPICHImplTraits>(moduleOp);
}

struct MPITransferDescriptor {
  Value dataPtr;
  Value count;
  Value dataType;
  SmallVector<Value> derivedTypePtrs;
};

static FailureOr<int64_t> getElementByteWidth(Location loc, Type type) {
  if (!type.isIntOrFloat()) {
    mlir::emitError(loc) << "cannot construct an MPI datatype for element type "
                         << type;
    return failure();
  }

  unsigned bitWidth = type.getIntOrFloatBitWidth();
  if (bitWidth == 0 || bitWidth % 8 != 0) {
    mlir::emitError(loc) << "MPI derived datatypes require byte-addressable "
                            "element types, got "
                         << type;
    return failure();
  }
  return static_cast<int64_t>(bitWidth / 8);
}

static void freeDerivedDataTypes(Location loc,
                                 ConversionPatternRewriter &rewriter,
                                 ModuleOp moduleOp,
                                 ArrayRef<Value> derivedTypePtrs) {
  if (derivedTypePtrs.empty())
    return;

  Type i32 = rewriter.getI32Type();
  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto freeType = LLVM::LLVMFunctionType::get(i32, {ptrType});
  LLVM::LLVMFuncOp freeDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "MPI_Type_free", freeType);
  for (Value typePtr : llvm::reverse(derivedTypePtrs))
    rewriter.create<LLVM::CallOp>(loc, freeDecl, ValueRange{typePtr});
}

// Build the pointer/count/datatype triple used by MPI_Send and MPI_Recv. A
// statically contiguous memref uses the ordinary element datatype. For a
// strided view, nested hvectors describe each memref dimension using the
// runtime descriptor sizes and strides. This handles both dynamic row slabs
// and column slices without packing them into a temporary buffer.
static FailureOr<MPITransferDescriptor> getTransferDescriptor(
    Location loc, ConversionPatternRewriter &rewriter, ModuleOp moduleOp,
    Value originalMemRef, Value memRef, Type elemType,
    MPIImplTraits &mpiTraits) {
  auto memRefType = dyn_cast<MemRefType>(originalMemRef.getType());
  if (!memRefType || isProvablyContiguous(memRefType)) {
    auto rawPtrAndSize = getRawPtrAndSize(
        loc, rewriter, originalMemRef, memRef, elemType);
    if (failed(rawPtrAndSize))
      return failure();
    auto [dataPtr, count] = *rawPtrAndSize;
    return MPITransferDescriptor{
        dataPtr, count, mpiTraits.getDataType(loc, rewriter, elemType), {}};
  }

  auto structType = dyn_cast<LLVM::LLVMStructType>(memRef.getType());
  if (!structType || structType.getBody().size() <= 4) {
    mlir::emitError(loc)
        << "cannot extract runtime strides from converted memref type "
        << memRef.getType();
    return failure();
  }

  FailureOr<int64_t> elementBytes = getElementByteWidth(loc, elemType);
  if (failed(elementBytes))
    return failure();

  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  Type i32 = rewriter.getI32Type();
  MemRefDescriptor desc(memRef);
  Value dataPtr = desc.alignedPtr(rewriter, loc);
  Value offset = desc.offset(rewriter, loc);
  dataPtr = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, dataPtr,
                                         offset);

  Value dataType = mpiTraits.getDataType(loc, rewriter, elemType);
  Type dataTypeType = dataType.getType();
  auto hvectorType = LLVM::LLVMFunctionType::get(
      i32, {i32, i32, rewriter.getI64Type(), dataTypeType, ptrType});
  LLVM::LLVMFuncOp hvectorDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "MPI_Type_create_hvector", hvectorType);
  auto commitType = LLVM::LLVMFunctionType::get(i32, {ptrType});
  LLVM::LLVMFuncOp commitDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "MPI_Type_commit", commitType);

  Value one = rewriter.create<LLVM::ConstantOp>(loc, i32, 1);
  SmallVector<Value> derivedTypePtrs;
  for (int dim = memRefType.getRank() - 1; dim >= 0; --dim) {
    if (!memRefType.isDynamicDim(dim) &&
        memRefType.getDimSize(dim) > std::numeric_limits<int32_t>::max()) {
      mlir::emitError(loc)
          << "MPI derived datatype dimension count exceeds signed 32-bit limit";
      return failure();
    }
    Value dimensionSize = desc.size(rewriter, loc, dim);
    Value dimensionCount =
        rewriter.create<LLVM::TruncOp>(loc, i32, dimensionSize);
    Value strideElements = desc.stride(rewriter, loc, dim);
    if (!strideElements.getType().isInteger(64)) {
      mlir::emitError(loc)
          << "MPI derived datatype byte stride requires 64-bit index type";
      return failure();
    }
    Value byteWidth = rewriter.create<LLVM::ConstantOp>(
        loc, strideElements.getType(), *elementBytes);
    Value byteStride =
        rewriter.create<LLVM::MulOp>(loc, strideElements, byteWidth);
    Value typePtr = rewriter
                        .create<LLVM::AllocaOp>(loc, ptrType, dataTypeType, one)
                        .getRes();

    rewriter.create<LLVM::CallOp>(
        loc, hvectorDecl,
        ValueRange{dimensionCount, one, byteStride, dataType, typePtr});
    dataType =
        rewriter.create<LLVM::LoadOp>(loc, dataTypeType, typePtr).getRes();
    derivedTypePtrs.push_back(typePtr);
  }

  Value finalTypePtr = derivedTypePtrs.back();
  rewriter.create<LLVM::CallOp>(loc, commitDecl, ValueRange{finalTypePtr});
  dataType = rewriter
                 .create<LLVM::LoadOp>(loc, dataTypeType, finalTypePtr)
                 .getRes();

  return MPITransferDescriptor{dataPtr, one, dataType,
                               std::move(derivedTypePtrs)};
}

//===----------------------------------------------------------------------===//
// InitOpLowering
//===----------------------------------------------------------------------===//

struct InitOpLowering : public ConvertOpToLLVMPattern<mpi::InitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::InitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());

    // instantiate nullptr `%nullptr = llvm.mlir.zero : !llvm.ptr`
    auto nullPtrOp = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
    Value llvmnull = nullPtrOp.getRes();

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    // LLVM Function type representing `i32 MPI_Init(ptr, ptr)`
    auto initFuncType =
        LLVM::LLVMFunctionType::get(rewriter.getI32Type(), {ptrType, ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl =
        getOrDefineFunction(moduleOp, loc, rewriter, "MPI_Init", initFuncType);

    // replace init with function call
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, initDecl,
                                              ValueRange{llvmnull, llvmnull});

    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommSizeOpLowering
//===----------------------------------------------------------------------===//

struct CommSizeOpLowering : public ConvertOpToLLVMPattern<mpi::CommSizeOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::CommSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto mpiTraits = MPIImplTraits::get(moduleOp);
    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // LLVM Function type representing `i32 MPI_Comm_size(ptr, ptr)`
    auto rankFuncType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType(), ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Comm_size", rankFuncType);

    // replace with function call
    auto one = rewriter.create<LLVM::ConstantOp>(loc, i32, 1);
    auto sizeptr = rewriter.create<LLVM::AllocaOp>(loc, ptrType, i32, one);
    auto callOp = rewriter.create<LLVM::CallOp>(
        loc, initDecl, ValueRange{comm, sizeptr.getRes()});

    // load the rank into a register
    auto loadedRank =
        rewriter.create<LLVM::LoadOp>(loc, i32, sizeptr.getResult());

    // if retval is checked, replace uses of retval with the results from the
    // call op
    SmallVector<Value> replacements;
    if (op.getRetval())
      replacements.push_back(callOp.getResult());

    // replace all uses, then erase op
    replacements.push_back(loadedRank.getRes());
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// FinalizeOpLowering
//===----------------------------------------------------------------------===//

struct FinalizeOpLowering : public ConvertOpToLLVMPattern<mpi::FinalizeOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::FinalizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get loc
    Location loc = op.getLoc();

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    // LLVM Function type representing `i32 MPI_Finalize()`
    auto initFuncType = LLVM::LLVMFunctionType::get(rewriter.getI32Type(), {});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Finalize", initFuncType);

    // replace init with function call
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, initDecl, ValueRange{});

    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommWorldOpLowering
//===----------------------------------------------------------------------===//

struct CommWorldOpLowering : public ConvertOpToLLVMPattern<mpi::CommWorldOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::CommWorldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto mpiTraits = MPIImplTraits::get(moduleOp);
    // get MPI_COMM_WORLD
    rewriter.replaceOp(op, mpiTraits->getCommWorld(op.getLoc(), rewriter));

    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommSplitOpLowering
//===----------------------------------------------------------------------===//

struct CommSplitOpLowering : public ConvertOpToLLVMPattern<mpi::CommSplitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::CommSplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto mpiTraits = MPIImplTraits::get(moduleOp);
    Type i32 = rewriter.getI32Type();
    Type ptrType = LLVM::LLVMPointerType::get(op->getContext());
    Location loc = op.getLoc();

    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());
    auto one = rewriter.create<LLVM::ConstantOp>(loc, i32, 1);
    auto outPtr =
        rewriter.create<LLVM::AllocaOp>(loc, ptrType, comm.getType(), one);

    // int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm * newcomm)
    auto funcType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType(), i32, i32, ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp funcDecl = getOrDefineFunction(moduleOp, loc, rewriter,
                                                    "MPI_Comm_split", funcType);

    auto callOp = rewriter.create<LLVM::CallOp>(
        loc, funcDecl,
        ValueRange{comm, adaptor.getColor(), adaptor.getKey(),
                   outPtr.getRes()});

    // load the communicator into a register
    Value res = rewriter.create<LLVM::LoadOp>(loc, i32, outPtr.getResult());
    res = rewriter.create<LLVM::SExtOp>(loc, rewriter.getI64Type(), res);

    // if retval is checked, replace uses of retval with the results from the
    // call op
    SmallVector<Value> replacements;
    if (op.getRetval())
      replacements.push_back(callOp.getResult());

    // replace op
    replacements.push_back(res);
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// BarrierOpLowering
//===----------------------------------------------------------------------===//

struct BarrierOpLowering : public ConvertOpToLLVMPattern<mpi::Barrier> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::Barrier op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto mpiTraits = MPIImplTraits::get(moduleOp);
    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // LLVM Function type representing `i32 MPI_Comm_rank(ptr, ptr)`
    auto rankFuncType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType()});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Barrier", rankFuncType);

    // replace with function call
    auto callOp = rewriter.create<LLVM::CallOp>(
        loc, initDecl, ValueRange{comm});


    rewriter.replaceOp(op, callOp.getResult());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommRankOpLowering
//===----------------------------------------------------------------------===//

struct CommRankOpLowering : public ConvertOpToLLVMPattern<mpi::CommRankOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::CommRankOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto mpiTraits = MPIImplTraits::get(moduleOp);
    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // LLVM Function type representing `i32 MPI_Comm_rank(ptr, ptr)`
    auto rankFuncType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType(), ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Comm_rank", rankFuncType);

    // replace with function call
    auto one = rewriter.create<LLVM::ConstantOp>(loc, i32, 1);
    auto rankptr = rewriter.create<LLVM::AllocaOp>(loc, ptrType, i32, one);
    auto callOp = rewriter.create<LLVM::CallOp>(
        loc, initDecl, ValueRange{comm, rankptr.getRes()});

    // load the rank into a register
    auto loadedRank =
        rewriter.create<LLVM::LoadOp>(loc, i32, rankptr.getResult());

    // if retval is checked, replace uses of retval with the results from the
    // call op
    SmallVector<Value> replacements;
    if (op.getRetval())
      replacements.push_back(callOp.getResult());

    // replace all uses, then erase op
    replacements.push_back(loadedRank.getRes());
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// SendOpLowering
//===----------------------------------------------------------------------===//

struct SendOpLowering : public ConvertOpToLLVMPattern<mpi::SendOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::SendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();
    Type elemType = op.getRef().getType().getElementType();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    // get MPI_COMM_WORLD, dataType and pointer
    auto mpiTraits = MPIImplTraits::get(moduleOp);
    auto transfer = getTransferDescriptor(loc, rewriter, moduleOp, op.getRef(),
                                          adaptor.getRef(), elemType,
                                          *mpiTraits);
    if (failed(transfer))
      return failure();
    Value dataPtr = transfer->dataPtr;
    Value size = transfer->count;
    Value dataType = transfer->dataType;
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // LLVM Function type representing `i32 MPI_send(data, count, datatype, dst,
    // tag, comm)`
    auto funcType = LLVM::LLVMFunctionType::get(
        i32, {ptrType, i32, dataType.getType(), i32, i32, comm.getType()});
    // get or create function declaration:
    LLVM::LLVMFuncOp funcDecl =
        getOrDefineFunction(moduleOp, loc, rewriter, "MPI_Send", funcType);

    // replace op with function call
    auto funcCall = rewriter.create<LLVM::CallOp>(
        loc, funcDecl,
        ValueRange{dataPtr, size, dataType, adaptor.getDest(), adaptor.getTag(),
                   comm});
    freeDerivedDataTypes(loc, rewriter, moduleOp,
                         transfer->derivedTypePtrs);
    if (op.getRetval())
      rewriter.replaceOp(op, funcCall.getResult());
    else
      rewriter.eraseOp(op);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// RecvOpLowering
//===----------------------------------------------------------------------===//

struct RecvOpLowering : public ConvertOpToLLVMPattern<mpi::RecvOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::RecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();
    Type i64 = rewriter.getI64Type();
    Type elemType = op.getRef().getType().getElementType();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    // get MPI_COMM_WORLD, dataType, status_ignore and pointer
    auto mpiTraits = MPIImplTraits::get(moduleOp);
    auto transfer = getTransferDescriptor(loc, rewriter, moduleOp, op.getRef(),
                                          adaptor.getRef(), elemType,
                                          *mpiTraits);
    if (failed(transfer))
      return failure();
    Value dataPtr = transfer->dataPtr;
    Value size = transfer->count;
    Value dataType = transfer->dataType;
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());
    Value statusIgnore = rewriter.create<LLVM::ConstantOp>(
        loc, i64, mpiTraits->getStatusIgnore());
    statusIgnore =
        rewriter.create<LLVM::IntToPtrOp>(loc, ptrType, statusIgnore);

    // LLVM Function type representing `i32 MPI_Recv(data, count, datatype, dst,
    // tag, comm)`
    auto funcType =
        LLVM::LLVMFunctionType::get(i32, {ptrType, i32, dataType.getType(), i32,
                                          i32, comm.getType(), ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp funcDecl =
        getOrDefineFunction(moduleOp, loc, rewriter, "MPI_Recv", funcType);

    // replace op with function call
    auto funcCall = rewriter.create<LLVM::CallOp>(
        loc, funcDecl,
        ValueRange{dataPtr, size, dataType, adaptor.getSource(),
                   adaptor.getTag(), comm, statusIgnore});
    freeDerivedDataTypes(loc, rewriter, moduleOp,
                         transfer->derivedTypePtrs);
    if (op.getRetval())
      rewriter.replaceOp(op, funcCall.getResult());
    else
      rewriter.eraseOp(op);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// AllReduceOpLowering
//===----------------------------------------------------------------------===//

struct AllReduceOpLowering : public ConvertOpToLLVMPattern<mpi::AllReduceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::AllReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();
    Type i64 = rewriter.getI64Type();
    Type elemType = op.getSendbuf().getType().getElementType();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto mpiTraits = MPIImplTraits::get(moduleOp);
    auto sendRawPtrAndSize =
        getRawPtrAndSize(loc, rewriter, op.getSendbuf(), adaptor.getSendbuf(), elemType);
    auto recvRawPtrAndSize =
        getRawPtrAndSize(loc, rewriter, op.getRecvbuf(), adaptor.getRecvbuf(), elemType);
    if (failed(sendRawPtrAndSize) || failed(recvRawPtrAndSize))
      return failure();
    auto [sendPtr, sendSize] = *sendRawPtrAndSize;
    auto [recvPtr, recvSize] = *recvRawPtrAndSize;

    // If input and output are the same, request in-place operation.
    if (adaptor.getSendbuf() == adaptor.getRecvbuf()) {
      sendPtr = rewriter.create<LLVM::ConstantOp>(
          loc, i64, reinterpret_cast<int64_t>(mpiTraits->getInPlace()));
      sendPtr = rewriter.create<LLVM::IntToPtrOp>(loc, ptrType, sendPtr);
    }

    Value dataType = mpiTraits->getDataType(loc, rewriter, elemType);
    Value mpiOp = mpiTraits->getMPIOp(loc, rewriter, op.getOp());
    Value commWorld = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // 'int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
    //                    MPI_Datatype datatype, MPI_Op op, MPI_Comm comm)'
    auto funcType = LLVM::LLVMFunctionType::get(
        i32, {ptrType, ptrType, i32, dataType.getType(), mpiOp.getType(),
              commWorld.getType()});
    // get or create function declaration:
    LLVM::LLVMFuncOp funcDecl =
        getOrDefineFunction(moduleOp, loc, rewriter, "MPI_Allreduce", funcType);

    // replace op with function call
    auto funcCall = rewriter.create<LLVM::CallOp>(
        loc, funcDecl,
        ValueRange{sendPtr, recvPtr, sendSize, dataType, mpiOp, commWorld});

    if (op.getRetval())
      rewriter.replaceOp(op, funcCall.getResult());
    else
      rewriter.eraseOp(op);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// DHIR collective lowering patterns
//===----------------------------------------------------------------------===//
//
// The standard MLIR MPI dialect supports basic point-to-point operations,
// allreduce, and barrier, but does not provide collective communication
// operations such as broadcast or vectorized all-gather. Consequently, the
// DHIR-to-MPI lowering stage emits `dhir.bcast` and `dhir.allgatherv`.
// The patterns below lower each operation to a direct MPI runtime call,
// matching the lowering approach used for `MPI_Init` and `MPI_Allreduce`.
//
// Note: Operations are matched by operation name rather than C++ class type,
// because DHIR dialect definitions are linked directly into the `dhir-opt`
// binary rather than compiled into an independent library linked here.
//
// Both lowering patterns utilize `getRawPtrAndSize`, ensuring that memref
// contiguity is verified and that signed 32-bit element-count overflow checks
// are enforced.

/// Lowers `dhir.bcast(buffer, root, comm)`
///   -> `MPI_Bcast(buf, count, datatype, root, comm)`
struct DhirBcastOpLowering : public ConvertToLLVMPattern {
  DhirBcastOpLowering(MLIRContext *context, const LLVMTypeConverter &converter)
      : ConvertToLLVMPattern("dhir.bcast", context, converter) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 3 || operands.size() != 3)
      return failure();

    Location loc = op->getLoc();
    Type i32 = rewriter.getI32Type();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());

    auto bufType = dyn_cast<MemRefType>(op->getOperand(0).getType());
    if (!bufType)
      return failure();
    Type elemType = bufType.getElementType();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto mpiTraits = MPIImplTraits::get(moduleOp);

    auto rawPtrAndSize = getRawPtrAndSize(loc, rewriter, op->getOperand(0),
                                          operands[0], elemType);
    if (failed(rawPtrAndSize))
      return failure();
    auto [dataPtr, count] = *rawPtrAndSize;

    Value dataType = mpiTraits->getDataType(loc, rewriter, elemType);
    Value comm = mpiTraits->castComm(loc, rewriter, operands[2]);

    // 'int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype,
    //                int root, MPI_Comm comm)'
    auto funcType = LLVM::LLVMFunctionType::get(
        i32, {ptrType, i32, dataType.getType(), i32, comm.getType()});
    LLVM::LLVMFuncOp funcDecl =
        getOrDefineFunction(moduleOp, loc, rewriter, "MPI_Bcast", funcType);

    rewriter.create<LLVM::CallOp>(
        loc, funcDecl,
        ValueRange{dataPtr, count, dataType, operands[1], comm});
    rewriter.eraseOp(op);
    return success();
  }
};

/// Lowers `dhir.allgatherv(buffer, counts, displacements, comm)`
///   -> `MPI_Allgatherv(MPI_IN_PLACE, 0, dtype, buffer, counts, displs, dtype,
///                      comm)`
///
/// `MPI_IN_PLACE` is utilized to replace sequential gather and broadcast phases.
/// Under the MPI specification, in-place semantics designate that each rank's
/// contribution resides directly at its assigned displacement within the shared
/// receive buffer.
struct DhirAllgathervOpLowering : public ConvertToLLVMPattern {
  DhirAllgathervOpLowering(MLIRContext *context,
                           const LLVMTypeConverter &converter)
      : ConvertToLLVMPattern("dhir.allgatherv", context, converter) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 4 || operands.size() != 4)
      return failure();

    Location loc = op->getLoc();
    Type i32 = rewriter.getI32Type();
    Type i64 = rewriter.getI64Type();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());

    auto bufType = dyn_cast<MemRefType>(op->getOperand(0).getType());
    auto countsType = dyn_cast<MemRefType>(op->getOperand(1).getType());
    auto displsType = dyn_cast<MemRefType>(op->getOperand(2).getType());
    if (!bufType || !countsType || !displsType)
      return failure();
    Type elemType = bufType.getElementType();

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto mpiTraits = MPIImplTraits::get(moduleOp);

    auto recv = getRawPtrAndSize(loc, rewriter, op->getOperand(0), operands[0],
                                 elemType);
    auto counts = getRawPtrAndSize(loc, rewriter, op->getOperand(1),
                                   operands[1], countsType.getElementType());
    auto displs = getRawPtrAndSize(loc, rewriter, op->getOperand(2),
                                   operands[2], displsType.getElementType());
    if (failed(recv) || failed(counts) || failed(displs))
      return failure();

    Value dataType = mpiTraits->getDataType(loc, rewriter, elemType);
    Value comm = mpiTraits->castComm(loc, rewriter, operands[3]);

    Value inPlace = rewriter.create<LLVM::ConstantOp>(
        loc, i64, reinterpret_cast<int64_t>(mpiTraits->getInPlace()));
    inPlace = rewriter.create<LLVM::IntToPtrOp>(loc, ptrType, inPlace);
    // Under MPI_IN_PLACE, sendcount and sendtype are ignored by standard-compliant
    // implementations. A valid datatype is provided instead of MPI_DATATYPE_NULL
    // to maintain portability across MPI implementations that validate arguments.
    Value zero = rewriter.create<LLVM::ConstantOp>(
        loc, i32, rewriter.getI32IntegerAttr(0));

    // 'int MPI_Allgatherv(const void *sendbuf, int sendcount,
    //                     MPI_Datatype sendtype, void *recvbuf,
    //                     const int *recvcounts, const int *displs,
    //                     MPI_Datatype recvtype, MPI_Comm comm)'
    auto funcType = LLVM::LLVMFunctionType::get(
        i32, {ptrType, i32, dataType.getType(), ptrType, ptrType, ptrType,
              dataType.getType(), comm.getType()});
    LLVM::LLVMFuncOp funcDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Allgatherv", funcType);

    rewriter.create<LLVM::CallOp>(loc, funcDecl,
                                  ValueRange{inPlace, zero, dataType,
                                             recv->first, counts->first,
                                             displs->first, dataType, comm});
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ConvertToLLVMPatternInterface implementation
//===----------------------------------------------------------------------===//

/// Implement the interface to convert Func to LLVM.
struct FuncToLLVMDialectInterface : public ConvertToLLVMPatternInterface {
  using ConvertToLLVMPatternInterface::ConvertToLLVMPatternInterface;
  /// Hook for derived dialect interface to provide conversion patterns
  /// and mark dialect legal for the conversion target.
  void populateConvertToLLVMConversionPatterns(
      ConversionTarget &target, LLVMTypeConverter &typeConverter,
      RewritePatternSet &patterns) const final {
    mpi::populateMPIToLLVMConversionPatterns(typeConverter, patterns);
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void mpi::populateMPIToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                              RewritePatternSet &patterns) {
  // Using i64 as a portable, intermediate type for !mpi.comm.
  // It would be nicer to somehow get the right type directly, but TLDI is not
  // available here.
  converter.addConversion([](mpi::CommType type) {
    return IntegerType::get(type.getContext(), 64);
  });
  patterns.add<CommRankOpLowering, CommSplitOpLowering, CommWorldOpLowering,
               FinalizeOpLowering, InitOpLowering, SendOpLowering,
               RecvOpLowering, AllReduceOpLowering, CommSizeOpLowering, BarrierOpLowering>(converter);
  // Register lowering patterns for DHIR collective operations (broadcast and
  // all-gather) not supported by the upstream MPI dialect. Matched by operation name.
  patterns.add<DhirBcastOpLowering, DhirAllgathervOpLowering>(
      patterns.getContext(), converter);
}

void mpi::registerConvertMPIToLLVMInterface(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, mpi::MPIDialect *dialect) {
    dialect->addInterfaces<FuncToLLVMDialectInterface>();
  });
}
