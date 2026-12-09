#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/mma_xe.hpp>
#include <cute/atom/mma_traits_xe.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

template <typename Operand> class FusedMatrixProbe;
template <bool MatrixEngine> class StridedMatrixProbe;

void add_compensated(float value, float& high, float& low)
{
    const float sum = high + value;
    const float contribution = sum - high;
    low += (high - (sum - contribution)) + (value - contribution);
    high = sum;
}

float restore_exponent(float high, float low, int exponent)
{
    const float restored = sycl::ldexp(high + low, exponent);
    if (sycl::fabs(restored) > std::numeric_limits<float>::min())
        return restored;
    const float units_high = sycl::ldexp(high, exponent + 149);
    const float units_low = sycl::ldexp(low, exponent + 149);
    float nearest = sycl::rint(units_high);
    const float remainder = (units_high - nearest) + units_low;
    if (remainder > 0.5f || (remainder == 0.5f && (int(nearest) & 1)))
        nearest += 1.0f;
    else if (remainder < -0.5f || (remainder == -0.5f && (int(nearest) & 1)))
        nearest -= 1.0f;
    return sycl::ldexp(nearest, -149);
}

template <typename Vector>
void encode_tf32(Vector& vector, int index, float value)
{
#ifdef __SYCL_DEVICE_ONLY__
    vector[index] = cute::tfloat32_t(value).raw();
#else
    vector[index] = cute::tfloat32_t(value);
#endif
}

template <bool MatrixEngine>
sycl::event launch_matrix(sycl::queue& queue, const float* input_a, const float* input_b,
                         const float* initial_c, float* output, int rows, int columns, int inner,
                         int stride_a_row, int stride_a_col, int stride_b_row, int stride_b_col,
                         float alpha, float beta, int batch = 1, int span_a = 0, int span_b = 0)
{
    using Atom = cute::XE_DPAS_TT<8, float, cute::tfloat32_t>;
    using Traits = cute::MMA_Traits<Atom>;
    const int column_tiles = (columns + 15) / 16;
    const int tiles = ((rows + 7) / 8) * column_tiles;
    return queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<StridedMatrixProbe<MatrixEngine>>(
            sycl::nd_range<1>(batch * tiles * 16, 16),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int lane = item.get_local_linear_id();
                const int matrix = int(item.get_group_linear_id()) / tiles;
                const int tile = int(item.get_group_linear_id()) % tiles;
                const int row_begin = (tile / column_tiles) * 8;
                const int col_begin = (tile % column_tiles) * 16;
                typename Atom::CVector accumulator;
                for (int index = 0; index < 8; ++index)
                    accumulator[index] = 0.0f;
                if constexpr (MatrixEngine) {
                    for (int offset = 0; offset < inner; ++offset) {
                        typename Atom::AVector fragments_a[3];
                        typename Atom::BVector fragments_b[3];
                        for (int index = 0; index < 4; ++index) {
                            const int coordinate = typename Traits::ALayout{}(cute::make_coord(lane, index));
                            const int row = row_begin + coordinate % 8;
                            const int depth = coordinate / 8;
                            const float value = row < rows && depth == 0
                                ? input_a[matrix * span_a + row * stride_a_row + offset * stride_a_col] : 0.0f;
                            int exponent = 0;
                            float remainder = sycl::isfinite(value) ? sycl::frexp(value, &exponent) : 0.0f;
                            for (int component = 0; component < 3; ++component) {
                                const float represented = float(cute::tfloat32_t(remainder));
                                encode_tf32(fragments_a[component], index, remainder);
                                remainder -= represented;
                            }
                        }
                        for (int index = 0; index < 8; ++index) {
                            const int coordinate = typename Traits::BLayout{}(cute::make_coord(lane, index));
                            const int column = col_begin + coordinate % 16;
                            const int depth = coordinate / 16;
                            const float value = column < columns && depth == 0
                                ? input_b[matrix * span_b + offset * stride_b_row + column * stride_b_col] : 0.0f;
                            int exponent = 0;
                            float remainder = sycl::isfinite(value) ? sycl::frexp(value, &exponent) : 0.0f;
                            for (int component = 0; component < 3; ++component) {
                                const float represented = float(cute::tfloat32_t(remainder));
                                encode_tf32(fragments_b[component], index, remainder);
                                remainder -= represented;
                            }
                        }
                        typename Atom::CVector product, product_high, product_low, zero;
                        for (int index = 0; index < 8; ++index) {
                            product_high[index] = 0.0f;
                            product_low[index] = 0.0f;
                            zero[index] = 0.0f;
                        }
                        for (int diagonal = 4; diagonal >= 0; --diagonal) {
                            for (int component_a = 0; component_a < 3; ++component_a) {
                                const int component_b = diagonal - component_a;
                                if (component_b >= 0 && component_b < 3) {
                                    Atom::fma(product, fragments_a[component_a], fragments_b[component_b], zero);
                                    for (int index = 0; index < 8; ++index) {
                                        float high = product_high[index], low = product_low[index];
                                        add_compensated(product[index], high, low);
                                        product_high[index] = high;
                                        product_low[index] = low;
                                    }
                                }
                            }
                        }
                        for (int index = 0; index < 8; ++index) {
                            const int row = row_begin + index;
                            const int column = col_begin + lane;
                            if (row < rows && column < columns) {
                                const float value_a = input_a[matrix * span_a + row * stride_a_row + offset * stride_a_col];
                                const float value_b = input_b[matrix * span_b + offset * stride_b_row + column * stride_b_col];
                                int exponent_a = 0, exponent_b = 0;
                                sycl::frexp(value_a, &exponent_a);
                                sycl::frexp(value_b, &exponent_b);
                                if (sycl::isnan(value_a) || sycl::isnan(value_b)
                                    || (sycl::isinf(value_a) && value_b == 0.0f)
                                    || (sycl::isinf(value_b) && value_a == 0.0f))
                                    accumulator[index] = std::numeric_limits<float>::quiet_NaN();
                                else if (sycl::isinf(value_a) || sycl::isinf(value_b))
                                    accumulator[index] += sycl::copysign(std::numeric_limits<float>::infinity(),
                                        sycl::signbit(value_a) != sycl::signbit(value_b) ? -1.0f : 1.0f);
                                else if (sycl::isfinite(accumulator[index])) {
                                    int exponent_accumulator = 0;
                                    sycl::frexp(accumulator[index], &exponent_accumulator);
                                    const int exponent_product = exponent_a + exponent_b;
                                    const int exponent = accumulator[index] == 0.0f ? exponent_product
                                        : sycl::max(exponent_product, exponent_accumulator);
                                    float high = sycl::ldexp(product_high[index], exponent_product - exponent);
                                    float low = sycl::ldexp(product_low[index], exponent_product - exponent);
                                    add_compensated(sycl::ldexp(accumulator[index], -exponent), high, low);
                                    accumulator[index] = restore_exponent(high, low, exponent);
                                }
                            }
                        }
                    }
                } else {
                    for (int index = 0; index < 8; ++index) {
                        const int row = row_begin + index;
                        const int column = col_begin + lane;
                        if (row < rows && column < columns) {
                            for (int depth = 0; depth < inner; ++depth)
                                accumulator[index] = sycl::fma(input_a[matrix * span_a + row * stride_a_row + depth * stride_a_col],
                                    input_b[matrix * span_b + depth * stride_b_row + column * stride_b_col], accumulator[index]);
                        }
                    }
                }
                for (int index = 0; index < 8; ++index) {
                    const int row = row_begin + index;
                    const int column = col_begin + lane;
                    if (row < rows && column < columns) {
                        const int address = matrix * rows * columns + row * columns + column;
                        output[address] = alpha * accumulator[index] + (beta == 0.0f ? 0.0f : beta * initial_c[address]);
                    }
                }
            });
    });
}

void matrix_probe(sycl::queue& queue, bool transpose_a, bool transpose_b, bool zero_beta, int batch = 1)
{
    constexpr int rows = 27, columns = 27, inner = 37;
    const int stride_a_row = transpose_a ? 1 : inner + 3;
    const int stride_a_col = transpose_a ? rows + 3 : 1;
    const int stride_b_row = transpose_b ? 1 : columns + 5;
    const int stride_b_col = transpose_b ? inner + 5 : 1;
    const int span_a = rows * inner + 3 * (rows + inner);
    const int span_b = inner * columns + 5 * (inner + columns);
    std::vector<float> input_a(batch * span_a, 0.0f);
    std::vector<float> input_b(batch * span_b, 0.0f);
    std::vector<float> initial_c(batch * rows * columns);
    std::mt19937 generator(17);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (int matrix = 0; matrix < batch; ++matrix) {
        for (int row = 0; row < rows; ++row)
            for (int depth = 0; depth < inner; ++depth)
                input_a[matrix * span_a + row * stride_a_row + depth * stride_a_col] = distribution(generator);
        for (int depth = 0; depth < inner; ++depth)
            for (int column = 0; column < columns; ++column)
                input_b[matrix * span_b + depth * stride_b_row + column * stride_b_col] = distribution(generator);
    }
    for (float& value : initial_c)
        value = zero_beta ? std::numeric_limits<float>::quiet_NaN() : distribution(generator);
    const float alpha = -0.75f, beta = zero_beta ? 0.0f : 0.5f;
    float* device_a = sycl::malloc_device<float>(input_a.size(), queue);
    float* device_b = sycl::malloc_device<float>(input_b.size(), queue);
    float* device_c = sycl::malloc_device<float>(initial_c.size(), queue);
    float* device_out = sycl::malloc_device<float>(initial_c.size(), queue);
    if (!device_a || !device_b || !device_c || !device_out) {
        sycl::free(device_a, queue); sycl::free(device_b, queue);
        sycl::free(device_c, queue); sycl::free(device_out, queue);
        throw std::runtime_error("Matrix probe allocation failed");
    }
    try {
        queue.memcpy(device_a, input_a.data(), input_a.size() * sizeof(float)).wait_and_throw();
        queue.memcpy(device_b, input_b.data(), input_b.size() * sizeof(float)).wait_and_throw();
        queue.memcpy(device_c, initial_c.data(), initial_c.size() * sizeof(float)).wait_and_throw();
        std::vector<float> matrix_result(initial_c.size()), vector_result(initial_c.size());
        launch_matrix<true>(queue, device_a, device_b, device_c, device_out, rows, columns, inner,
            stride_a_row, stride_a_col, stride_b_row, stride_b_col, alpha, beta, batch, span_a, span_b).wait_and_throw();
        queue.memcpy(matrix_result.data(), device_out, matrix_result.size() * sizeof(float)).wait_and_throw();
        launch_matrix<false>(queue, device_a, device_b, device_c, device_out, rows, columns, inner,
            stride_a_row, stride_a_col, stride_b_row, stride_b_col, alpha, beta, batch, span_a, span_b).wait_and_throw();
        queue.memcpy(vector_result.data(), device_out, vector_result.size() * sizeof(float)).wait_and_throw();
        double maximum_matrix_error = 0.0, maximum_vector_error = 0.0;
                for (int matrix = 0; matrix < batch; ++matrix) {
                    for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                double reference = 0.0;
                for (int depth = 0; depth < inner; ++depth)
                    reference += double(input_a[matrix * span_a + row * stride_a_row + depth * stride_a_col])
                        * double(input_b[matrix * span_b + depth * stride_b_row + column * stride_b_col]);
                const int index = matrix * rows * columns + row * columns + column;
                reference = alpha * reference + (zero_beta ? 0.0 : beta * double(initial_c[index]));
                const double matrix_error = std::abs(matrix_result[index] - reference);
                const double vector_error = std::abs(vector_result[index] - reference);
                if (!std::isfinite(matrix_result[index]) || !std::isfinite(vector_result[index])
                    || matrix_error > 1.0e-5 + 1.0e-5 * std::abs(reference)
                    || vector_error > 1.0e-5 + 1.0e-5 * std::abs(reference))
                    throw std::runtime_error("Strided matrix output failed FP64-reference tolerance");
                if (matrix_result[index] != vector_result[index])
                    throw std::runtime_error("Reconstructed matrix output differs from same-order FP32 FMA");
                maximum_matrix_error = std::max(maximum_matrix_error, matrix_error);
                maximum_vector_error = std::max(maximum_vector_error, vector_error);
            }
          }
        }
        std::cout << "strided_3component transpose_a=" << transpose_a << " transpose_b=" << transpose_b
                  << " beta=" << beta << " batch=" << batch << " shape=27,27,37 max_matrix_error=" << maximum_matrix_error
                  << " max_vector_error=" << maximum_vector_error << '\n';
        if (batch > 1) {
            double matrix_ns = 0.0, vector_ns = 0.0;
            constexpr int warmup = 5, measured = 25;
            for (int iteration = 0; iteration < warmup + measured; ++iteration) {
                for (bool matrix_engine : {true, false}) {
                    auto event = matrix_engine
                        ? launch_matrix<true>(queue, device_a, device_b, device_c, device_out, rows, columns, inner,
                            stride_a_row, stride_a_col, stride_b_row, stride_b_col, alpha, beta, batch, span_a, span_b)
                        : launch_matrix<false>(queue, device_a, device_b, device_c, device_out, rows, columns, inner,
                            stride_a_row, stride_a_col, stride_b_row, stride_b_col, alpha, beta, batch, span_a, span_b);
                    event.wait_and_throw();
                    if (iteration >= warmup) {
                        const auto begin = event.get_profiling_info<sycl::info::event_profiling::command_start>();
                        const auto end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
                        (matrix_engine ? matrix_ns : vector_ns) += double(end - begin);
                    }
                }
            }
            std::cout << "warmed_kernel_mean_us batch=" << batch << " measured=" << measured
                      << " xmx_9product=" << matrix_ns / measured / 1000.0
                      << " vector_fma=" << vector_ns / measured / 1000.0
                      << " xmx_to_vector_ratio=" << matrix_ns / vector_ns << '\n';
        }
    } catch (...) {
        sycl::free(device_a, queue); sycl::free(device_b, queue);
        sycl::free(device_c, queue); sycl::free(device_out, queue);
        throw;
    }
    sycl::free(device_a, queue); sycl::free(device_b, queue);
    sycl::free(device_c, queue); sycl::free(device_out, queue);
}

int contract_probe(sycl::queue& queue)
{
    struct ContractCase {
        const char* name;
        float input_a[2];
        float input_b[2];
        int inner = 1;
    };
    const ContractCase cases[] = {
        {"finite_rounding_overflow", {std::numeric_limits<float>::max()}, {0.25f}},
        {"finite_times_zero", {std::numeric_limits<float>::max()}, {0.0f}},
        {"positive_infinity", {std::numeric_limits<float>::infinity()}, {1.0f}},
        {"subnormal_times_large_normal", {std::numeric_limits<float>::denorm_min()}, {std::ldexp(1.0f, 126)}},
        {"negative_infinity", {-std::numeric_limits<float>::infinity()}, {1.0f}},
        {"infinity_times_zero", {std::numeric_limits<float>::infinity()}, {0.0f}},
        {"nan_operand", {std::numeric_limits<float>::quiet_NaN()}, {1.0f}},
        {"fused_cancellation", {-std::ldexp(1.0f, 100), std::ldexp(1.0f + std::ldexp(1.0f, -23), 50)},
            {1.0f, std::ldexp(1.0f - std::ldexp(1.0f, -23), 50)}, 2},
        {"fused_product_overflow", {-std::numeric_limits<float>::max(), std::numeric_limits<float>::max()},
            {1.0f, 1.5f}, 2},
        {"subnormal_double_rounding", {std::ldexp(1.0f + std::ldexp(1.0f, -23), -126)},
            {0.5f * (1.0f + std::ldexp(1.0f, -21))}},
        {"negative_subnormal_double_rounding", {-std::ldexp(1.0f + std::ldexp(1.0f, -23), -126)},
            {0.5f * (1.0f + std::ldexp(1.0f, -21))}},
    };
    float* device_a = sycl::malloc_device<float>(2, queue);
    float* device_b = sycl::malloc_device<float>(2, queue);
    float* device_c = sycl::malloc_device<float>(1, queue);
    float* device_out = sycl::malloc_device<float>(1, queue);
    int failures = 0;
    try {
        if (!device_a || !device_b || !device_c || !device_out)
            throw std::runtime_error("Contract probe allocation failed");
        const float initial = 0.0f;
        queue.memcpy(device_c, &initial, sizeof(float)).wait_and_throw();
        for (const auto& test_case : cases) {
            queue.memcpy(device_a, test_case.input_a, sizeof(test_case.input_a)).wait_and_throw();
            queue.memcpy(device_b, test_case.input_b, sizeof(test_case.input_b)).wait_and_throw();
            float matrix_result = 0.0f, vector_result = 0.0f;
            launch_matrix<true>(queue, device_a, device_b, device_c, device_out,
                1, 1, test_case.inner, test_case.inner, 1, 1, 1, 1.0f, 0.0f).wait_and_throw();
            queue.memcpy(&matrix_result, device_out, sizeof(float)).wait_and_throw();
            launch_matrix<false>(queue, device_a, device_b, device_c, device_out,
                1, 1, test_case.inner, test_case.inner, 1, 1, 1, 1.0f, 0.0f).wait_and_throw();
            queue.memcpy(&vector_result, device_out, sizeof(float)).wait_and_throw();
            float reference = 0.0f;
            for (int depth = 0; depth < test_case.inner; ++depth)
                reference = std::fma(test_case.input_a[depth], test_case.input_b[depth], reference);
            const bool passed = std::isnan(reference)
                ? std::isnan(matrix_result) && std::isnan(vector_result)
                : matrix_result == reference && vector_result == reference;
            failures += !passed;
            std::cout << "fp32_contract " << test_case.name << " reference=" << reference
                      << " matrix=" << matrix_result << " vector=" << vector_result
                      << " status=" << (passed ? "PASS" : "FAIL") << '\n';
        }
    } catch (...) {
        sycl::free(device_a, queue); sycl::free(device_b, queue);
        sycl::free(device_c, queue); sycl::free(device_out, queue);
        throw;
    }
    sycl::free(device_a, queue); sycl::free(device_b, queue);
    sycl::free(device_c, queue); sycl::free(device_out, queue);
    return failures;
}

template <typename Operand>
void probe(sycl::queue& queue, const char* name, float input_a, float input_b)
{
    using Atom = cute::XE_DPAS_TT<8, float, Operand>;
    constexpr size_t batch = 64;
    constexpr size_t lanes = 16;
    constexpr size_t outputs = 8;
    constexpr size_t count = batch * lanes * outputs;
    auto result = sycl::malloc_device<float>(count, queue);
    if (!result)
        throw std::runtime_error("SYCL device allocation failed");

    try {
        auto event = queue.submit([&](sycl::handler& handler) {
            handler.parallel_for<FusedMatrixProbe<Operand>>(
                sycl::nd_range<1>(batch * lanes, lanes),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    typename Atom::AVector operand_a;
                    typename Atom::BVector operand_b;
                    typename Atom::CVector accumulator;
                    typename Atom::DVector product;
                    for (size_t index = 0; index < sizeof(operand_a) / sizeof(Operand); ++index) {
#ifdef __SYCL_DEVICE_ONLY__
                        operand_a[index] = Operand(input_a).raw();
#else
                        operand_a[index] = Operand(input_a);
#endif
                    }
                    for (size_t index = 0; index < sizeof(operand_b) / sizeof(Operand); ++index) {
#ifdef __SYCL_DEVICE_ONLY__
                        operand_b[index] = Operand(input_b).raw();
#else
                        operand_b[index] = Operand(input_b);
#endif
                    }
                    for (size_t index = 0; index < outputs; ++index)
                        accumulator[index] = 0.0f;
                    Atom::fma(product, operand_a, operand_b, accumulator);
                    for (size_t index = 0; index < outputs; ++index)
                        result[item.get_global_linear_id() * outputs + index] = 0.5f * product[index] + 6.0f;
                });
        });
        event.wait_and_throw();
        std::vector<float> host(count);
        queue.memcpy(host.data(), result, count * sizeof(float)).wait_and_throw();
        const float converted_a = float(Operand(input_a));
        const float converted_b = float(Operand(input_b));
        const float converted_reference = 0.5f * Atom::K * converted_a * converted_b + 6.0f;
        const float fp32_reference = 0.5f * Atom::K * input_a * input_b + 6.0f;
        float maximum_error = 0.0f;
        for (float value : host) {
            if (!std::isfinite(value) || value != converted_reference)
                throw std::runtime_error("DPAS output does not match its operand-precision reference");
            maximum_error = std::max(maximum_error, std::abs(value - fp32_reference));
        }
        const auto begin = event.template get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto end = event.template get_profiling_info<sycl::info::event_profiling::command_end>();
        std::cout << name << " k=" << Atom::K << " batch=" << batch << " fused_kernel_us="
                  << double(end - begin) / 1000.0 << " fp32_reference=" << fp32_reference
                  << " result=" << host.front() << " max_fp32_error=" << maximum_error << '\n';
        if (input_a != converted_a && maximum_error == 0.0f)
            throw std::runtime_error("Precision-sensitive probe failed to discriminate operand rounding");
    } catch (...) {
        sycl::free(result, queue);
        throw;
    }
    sycl::free(result, queue);
}

int main()
{
    try {
        bool found = false;
        int contract_failures = 0;
        std::cout.precision(10);
        for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (device.get_backend() != sycl::backend::ext_oneapi_level_zero)
                continue;
            const auto subgroup_sizes = device.get_info<sycl::info::device::sub_group_sizes>();
            if (std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 16) == subgroup_sizes.end())
                throw std::runtime_error("SYCL*TLA DPAS probe requires a supported 16-lane subgroup");
            sycl::queue queue(device, [](sycl::exception_list exceptions) {
                for (auto& exception : exceptions)
                    std::rethrow_exception(exception);
            }, sycl::property::queue::enable_profiling{});
            found = true;
            std::cout << "device=" << device.get_info<sycl::info::device::name>() << '\n';
            probe<cute::bfloat16_t>(queue, "bf16_exact", 1.5f, 2.0f);
            probe<cute::tfloat32_t>(queue, "tf32_exact", 1.5f, 2.0f);
            probe<cute::tfloat32_t>(queue, "tf32_precision_loss", 1.0f + std::ldexp(1.0f, -12), 1.0f);
            for (bool transpose_a : {false, true})
                for (bool transpose_b : {false, true})
                    for (bool zero_beta : {false, true})
                        matrix_probe(queue, transpose_a, transpose_b, zero_beta);
            matrix_probe(queue, false, false, false, 1024);
            contract_failures += contract_probe(queue);
        }
        if (!found)
            throw std::runtime_error("No Level Zero GPU found");
        if (contract_failures)
            throw std::runtime_error("Three-component TF32 reconstruction failed the FP32 contract in "
                + std::to_string(contract_failures) + " device cases; production integration is blocked");
        std::cout << "Probe passed: device GEMM and epilogue are fused; single-pass TF32 is not full FP32.\n";
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}