# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast, Dict, List

import executorch.backends.qualcomm.python.PyQnnWrapperAdaptor as PyQnnWrapper

import numpy as np
import torch
from executorch.backends.qualcomm.utils.constants import (
    QCOM_DTYPE,
    QCOM_ENCODING,
    QCOM_QUANT_MAX,
    QCOM_QUANT_MIN,
    QCOM_SCALE,
    QCOM_ZERO_POINT,
    QCOM_DATA,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.backends.qualcomm.builders.utils import unpack_gptqv2, hvx_preprocess_weights, unpack_weights
import logging

from .node_visitor import NodeVisitor, register_node_visitor
from .qnn_constants import (
    OpTMANLinear,
    OpTMANPrecompute,
    OpTMANFinalize,
    OpTMANLUTDequant,
    OpConvert,
    OpSplit,
    OpConv2d,
    OpConcat,
    QNN_OP_PACKAGE_NAME_TMAN,
    QNN_OP_PACKAGE_NAME_QTI_AISW,
)
from .utils import get_parameter


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _get_c_size(
    m: int,
    bits: int,
) -> int:
    # float32
    c_size = m * bits
    return c_size * 4


def _get_l_size(
    k: int,
    group_size: int,
    need_dequant: bool = True,
) -> int:
    LUT_G = 4
    LUT_SIZE = 16
    ACT_GROUP_SIZE = 256
    # float16
    x_size = k if need_dequant else 0
    # int16
    l_size = k // LUT_G * LUT_SIZE
    # float32
    ls_size = 1 if (ACT_GROUP_SIZE == -1) else (k // ACT_GROUP_SIZE)
    # float32
    lb_size = 1 if (group_size == 0) else (k // group_size)
    return x_size * 2 + l_size * 2 + max(ls_size * 4, 128) + max(lb_size * 4, 128)


def _decide_tile_size(
    dim_size: int,
    total_size: int,
    vtcm_size_in_mb: int = 8,
    n_threads: int = 6,
    divider: int = 2,
) -> int:
    max_tile_size = vtcm_size_in_mb * 1024 * 1024 // n_threads
    res = dim_size
    success = False
    for s in range(dim_size // divider, 0, -1):
        chunk_size = s * divider
        if dim_size % chunk_size != 0:
            continue
        res = chunk_size
        if total_size // dim_size * res < max_tile_size:
            success = True
            break
    if not success:
        logger.warning(f"Can't find optimal tile size that is multiple of {divider} and fits in VTCM, use {res} as workaround")
    return res


@register_node_visitor
class TMANLinear(NodeVisitor):
    target = ["tman.linear.default", "tman.bitnet_linear.default"]

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.add_convert = True

    def define_node(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[str, PyQnnWrapper.TensorWrapper],
    ) -> PyQnnWrapper.PyQnnOpWrapper:
        input_node = node.args[0]
        input_tensor = self.get_tensor(input_node, node)
        input_tensor_wrapper = self.define_tensor(
            input_node,
            node,
            input_tensor,
            PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        if node.target.__name__ == "tman.linear.default":
            qweight_node = node.args[1]
            qweight_tensor = get_parameter(qweight_node, self.edge_program)
            scales_node = node.args[2]
            scales_tensor = get_parameter(scales_node, self.edge_program)
            qzeros_node = node.args[3]
            qzeros_tensor = get_parameter(qzeros_node, self.edge_program)
            group_size = cast(int, node.args[7])
            bits = cast(int, node.args[8])
            symmetric = cast(bool, node.args[9])
            gptq_v2 = cast(bool, node.args[10])

            qweight_repacked, scales_repacked, zeros_repacked, ref_bits, ref_group_size, ref_symmetric = unpack_gptqv2(
                qweight_tensor.detach().numpy(),
                scales_tensor.detach().numpy(),
                qzeros_tensor.detach().numpy(),
                gptq_v2,
            )
            assert ref_bits == bits and ref_group_size == group_size and ref_symmetric == symmetric, (
                f"TMANLinear: bits/group_size/symmetric mismatch, {ref_bits}/{ref_group_size}/{ref_symmetric} != {bits}/{group_size}/{symmetric}"
            )
            is_bitnet = False
        elif node.target.__name__ == "tman.bitnet_linear.default":
            qweight_node = node.args[1]
            qweight_tensor = get_parameter(qweight_node, self.edge_program)
            scales_node = node.args[2]
            scales_tensor = get_parameter(scales_node, self.edge_program)
            group_size = 0
            bits = 2
            symmetric = True

            qweight_repacked = (unpack_weights(qweight_tensor.detach(), dtype=torch.int8) + 2).to(torch.uint8).numpy()
            scales_repacked = scales_tensor.detach().numpy()
            zeros_repacked = None
            is_bitnet = True
        else:
            raise NotImplementedError(f"Unsupported node target: {node.target.__name__}")

        output_tensor = self.get_tensor(node, node)
        output_tensor_wrapper = self.define_tensor(
            node,
            node,
            output_tensor,
            PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        n = input_tensor.shape[-2]
        k = input_tensor.shape[-1]
        m = output_tensor.shape[-1]
        bsz = output_tensor.shape[0]

        zeros_repacked = zeros_repacked if not symmetric else None
        vec_p = 128
        total_size = qweight_repacked.nbytes + max((scales_repacked.size + (zeros_repacked.size if zeros_repacked is not None else 0)) * np.dtype("float16").itemsize, 128)
        tile_p = _decide_tile_size(m*bits, total_size, divider=bits*vec_p)
        qweight_repacked, scales_repacked = hvx_preprocess_weights(qweight_repacked, scales_repacked, zeros_repacked, bits, tile_p=tile_p, vec_p=vec_p)
        logger.info(f"TMANLinear: m={m}, k={k}, bits={bits}, tile_p={tile_p}, qweight({qweight_repacked.shape})")

        qweight_tensor_wrapper = self.define_tensor(
            qweight_node,
            node,
            torch.from_numpy(qweight_repacked),
            PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC,
            nodes_to_wrappers,
        )
        no_quant_encoding, no_quant_configs = (
            PyQnnWrapper.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED,
            {},
        )

        # TODO: deal with batch size
        if n > 1:
            if is_bitnet:
                n_splits = m * bits // tile_p
                chunk_size = qweight_repacked.shape[1]

                # Split the weight tensor into n_splits parts
                w_split_wrappers = [
                    self.define_custom_tensor_wrapper(
                        node_name=node.name + f"_w_split_tensor_{wrapper_idx}",
                        tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                        dtype=PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
                        quant_encoding=no_quant_encoding,
                        quant_configs=no_quant_configs,
                        dims=torch.Size((1, chunk_size)),
                        tensor=None,
                        is_fake_tensor=True,
                        nodes_to_wrappers=nodes_to_wrappers,
                        wrapper_idx=wrapper_idx,
                    ) for wrapper_idx in range(n_splits)
                ]
                split_indices = [i for i in range(1, n_splits)]
                split_indices_shape = [len(split_indices)]
                split_op = PyQnnWrapper.PyQnnOpWrapper(
                    node.name + "_w_split",
                    QNN_OP_PACKAGE_NAME_QTI_AISW,
                    OpSplit.op_name,
                )
                split_op.AddInputTensors([qweight_tensor_wrapper])
                split_op.AddOutputTensors(w_split_wrappers)
                split_op.AddTensorParam(
                    OpSplit.param_split_index,
                    PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                    len(split_indices_shape),
                    split_indices_shape,
                    np.array(split_indices, dtype=np.uint32),
                    True,
                )
                split_op.AddScalarParam(
                    OpSplit.param_axis,
                    PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                    {QCOM_DATA: np.uint32(0)},
                )

                # Dequant
                quant_encoding, quant_configs = self.make_qnn_per_tensor_config({
                    QCOM_SCALE: 0,
                    QCOM_ZERO_POINT: 128,
                    QCOM_QUANT_MIN: 0,
                    QCOM_QUANT_MAX: 255,
                    QCOM_DTYPE: torch.uint8,
                    QCOM_ENCODING: exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                })
                dqgemm_ops = []
                conv_out_tensor_wrappers = []
                for wrapper_idx, w_split_wrapper in enumerate(w_split_wrappers):
                    w_dq_split_wrapper = self.define_custom_tensor_wrapper(
                        node_name=node.name + f"_w_dq_tensor_{wrapper_idx}",
                        tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                        dtype=PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8,
                        quant_encoding=quant_encoding,
                        quant_configs=quant_configs,
                        dims=torch.Size((1, 1, k, m // n_splits)),
                        tensor=None,
                        is_fake_tensor=True,
                        nodes_to_wrappers=nodes_to_wrappers,
                        wrapper_idx=wrapper_idx,
                    )
                    w_dq_op = PyQnnWrapper.PyQnnOpWrapper(
                        node.name + f"_w_dq_{wrapper_idx}",
                        QNN_OP_PACKAGE_NAME_TMAN,
                        OpTMANLUTDequant.op_name,
                    )
                    w_dq_op.AddInputTensors([w_split_wrapper])
                    w_dq_op.AddOutputTensors([w_dq_split_wrapper])
                    w_dq_op.AddScalarParam(
                        OpTMANLUTDequant.param_group_size,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
                        {QCOM_DATA: np.int32(group_size)},
                    )
                    w_dq_op.AddScalarParam(
                        OpTMANLUTDequant.param_bits,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
                        {QCOM_DATA: np.int32(bits)},
                    )
                    w_dq_op.AddScalarParam(
                        OpTMANLUTDequant.param_symmetric,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
                        {QCOM_DATA: np.int32(symmetric)},
                    )
                    dqgemm_ops.append(w_dq_op)

                    # Conv2D
                    out_quant_encoding, out_quant_configs = self.get_quant_encoding_conf(node, node)
                    # NHWC
                    conv_out_shape = torch.Size((bsz, n, 1, m // n_splits))
                    conv_out_tensor_wrapper = self.define_custom_tensor_wrapper(
                        node_name=node.name + f"_conv_out_tensor_{wrapper_idx}",
                        tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                        dtype=self.get_data_type(output_tensor, out_quant_configs),
                        quant_encoding=out_quant_encoding,
                        quant_configs=out_quant_configs,
                        dims=conv_out_shape,
                        tensor=None,
                        is_fake_tensor=True,
                        nodes_to_wrappers=nodes_to_wrappers,
                        wrapper_idx=wrapper_idx,
                    )
                    conv_out_tensor_wrappers.append(conv_out_tensor_wrapper)
                    conv_op = PyQnnWrapper.PyQnnOpWrapper(
                        node.name,
                        QNN_OP_PACKAGE_NAME_QTI_AISW,
                        OpConv2d.op_name,
                    )
                    conv_op.AddInputTensors([input_tensor_wrapper, w_dq_split_wrapper])
                    conv_op.AddOutputTensors([conv_out_tensor_wrapper])
                    stride = [1, 1]
                    stride_shape = [len(stride)]
                    conv_op.AddTensorParam(
                        OpConv2d.param_stride,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                        len(stride_shape),
                        stride_shape,
                        np.array(stride, dtype=np.uint32),
                        True,
                    )
                    padding = [0, 0]
                    padding_shape = [len(padding), 2]
                    conv_op.AddTensorParam(
                        OpConv2d.param_pad_amount,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                        len(padding_shape),
                        padding_shape,
                        np.array(
                            [[padding[0], padding[0]], [padding[1], padding[1]]],
                            dtype=np.uint32,
                        ),
                        True,
                    )
                    dilation = [1, 1]
                    dilation_shape = [len(dilation)]
                    conv_op.AddTensorParam(
                        OpConv2d.param_dilation,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                        len(dilation_shape),
                        dilation_shape,
                        np.array(dilation, dtype=np.uint32),
                        True,
                    )
                    conv_op.AddScalarParam(
                        OpConv2d.param_group,
                        PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                        {QCOM_DATA: np.uint32(1)},
                    )
                    dqgemm_ops.append(conv_op)

                # Concat conv_out_tensor_wrappers to output_tensor_wrapper
                concat_op = PyQnnWrapper.PyQnnOpWrapper(
                    node.name + "_concat",
                    QNN_OP_PACKAGE_NAME_QTI_AISW,
                    OpConcat.op_name,
                )
                concat_op.AddInputTensors(conv_out_tensor_wrappers)
                concat_op.AddOutputTensors([output_tensor_wrapper])
                concat_op.AddScalarParam(
                    OpConcat.param_axis,
                    PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
                    {QCOM_DATA: np.uint32(3)},
                )

                return [split_op, *dqgemm_ops, concat_op]

            else:
                raise NotImplementedError(
                    "TMANLinear: n > 1 is not supported for non-bitnet linear layers"
                )

        scales_tensor_wrapper = self.define_tensor(
            scales_node,
            node,
            torch.from_numpy(scales_repacked),
            PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC,
            nodes_to_wrappers,
        )

        # do not quantize scratch buffer
        l_tensor_wrapper = self.define_custom_tensor_wrapper(
            node_name=node.name + "_precompute",
            tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            dtype=PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_8,
            quant_encoding=no_quant_encoding,
            quant_configs=no_quant_configs,
            dims=torch.Size((1, _get_l_size(k, group_size, not self.add_convert))),
            tensor=None,  # Unused when is_fake_tensor is True
            is_fake_tensor=True,
            nodes_to_wrappers=nodes_to_wrappers,
        )
        c_tensor_wrapper = self.define_custom_tensor_wrapper(
            node_name=node.name + "_linear",
            tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            dtype=PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_UINT_8,
            quant_encoding=no_quant_encoding,
            quant_configs=no_quant_configs,
            dims=torch.Size((1, _get_c_size(m, bits))),
            tensor=None,  # Unused when is_fake_tensor is True
            is_fake_tensor=True,
            nodes_to_wrappers=nodes_to_wrappers,
        )

        if self.add_convert:
            intermediate_input_tensor_wrapper = self.define_custom_tensor_wrapper(
                node_name=node.name + "_input_converted",
                tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                dtype=PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_FLOAT_16,
                quant_encoding=no_quant_encoding,
                quant_configs=no_quant_configs,
                dims=input_tensor.size(),
                tensor=None,
                is_fake_tensor=True,
                nodes_to_wrappers=nodes_to_wrappers,
            )
            intermediate_output_tensor_wrapper = self.define_custom_tensor_wrapper(
                node_name=node.name + "_output_converted",
                tensor_type=PyQnnWrapper.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                dtype=PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_FLOAT_16,
                quant_encoding=no_quant_encoding,
                quant_configs=no_quant_configs,
                dims=output_tensor.size(),
                tensor=None,
                is_fake_tensor=True,
                nodes_to_wrappers=nodes_to_wrappers,
            )
            input_convert_op = PyQnnWrapper.PyQnnOpWrapper(
                node.name + "_input_convert",
                QNN_OP_PACKAGE_NAME_QTI_AISW,
                OpConvert.op_name,
            )
            input_convert_op.AddInputTensors([input_tensor_wrapper])
            input_convert_op.AddOutputTensors([intermediate_input_tensor_wrapper])

            output_convert_op = PyQnnWrapper.PyQnnOpWrapper(
                node.name + "_output_convert",
                QNN_OP_PACKAGE_NAME_QTI_AISW,
                OpConvert.op_name,
            )
            output_convert_op.AddInputTensors([intermediate_output_tensor_wrapper])
            output_convert_op.AddOutputTensors([output_tensor_wrapper])

            input_tensor_wrapper = intermediate_input_tensor_wrapper
            output_tensor_wrapper = intermediate_output_tensor_wrapper

        precompute_op = PyQnnWrapper.PyQnnOpWrapper(
            node.name + "_precompute",
            QNN_OP_PACKAGE_NAME_TMAN,
            OpTMANPrecompute.op_name,
        )
        precompute_op.AddInputTensors([input_tensor_wrapper])
        precompute_op.AddOutputTensors([l_tensor_wrapper])
        precompute_op.AddScalarParam(
            OpTMANPrecompute.param_group_size,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(group_size)},
        )
        precompute_op.AddScalarParam(
            OpTMANPrecompute.param_bits,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(bits)},
        )
        precompute_op.AddScalarParam(
            OpTMANPrecompute.param_symmetric,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(symmetric)},
        )

        linear_op = PyQnnWrapper.PyQnnOpWrapper(
            node.name,
            QNN_OP_PACKAGE_NAME_TMAN,
            OpTMANLinear.op_name,
        )
        linear_op.AddInputTensors([l_tensor_wrapper, qweight_tensor_wrapper, scales_tensor_wrapper])
        linear_op.AddOutputTensors([c_tensor_wrapper])
        linear_op.AddScalarParam(
            OpTMANLinear.param_group_size,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(group_size)},
        )
        linear_op.AddScalarParam(
            OpTMANLinear.param_bits,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(bits)},
        )
        linear_op.AddScalarParam(
            OpTMANLinear.param_symmetric,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(symmetric)},
        )

        finalize_op = PyQnnWrapper.PyQnnOpWrapper(
            node.name + "_finalize",
            QNN_OP_PACKAGE_NAME_TMAN,
            OpTMANFinalize.op_name,
        )
        finalize_op.AddInputTensors([c_tensor_wrapper])
        finalize_op.AddOutputTensors([output_tensor_wrapper])
        finalize_op.AddScalarParam(
            OpTMANFinalize.param_group_size,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(group_size)},
        )
        finalize_op.AddScalarParam(
            OpTMANFinalize.param_bits,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(bits)},
        )
        finalize_op.AddScalarParam(
            OpTMANFinalize.param_symmetric,
            PyQnnWrapper.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(symmetric)},
        )

        if self.add_convert:
            return [input_convert_op, precompute_op, linear_op, finalize_op, output_convert_op]
        return [precompute_op, linear_op, finalize_op]
