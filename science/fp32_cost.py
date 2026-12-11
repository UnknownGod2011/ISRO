"""Analytical work, traffic and storage ledger for the pinned FP32 development graph."""

import argparse
import json
import math
from pathlib import Path

from science import fp32_interface as fi

CORE = 32
CLOCK_HZ = 100_000_000
# Optimistic compute assumptions. Neither achievable issue rate nor routing is verified.
MACS_PER_CYCLE = 128  # 160 scalar lanes at assumed 80% effective occupancy
AUX_PER_CYCLE = 16
SOFTMAX_CYCLES = 20
DDR_LINE_BYTES = 64
SEPARATE_IO_MBPS = (46.55, 33.01)


def operator(name, source, target, cin, cout, hw, kernel=(1, 1), groups=1,
             dropped_sites=0, auxiliary_per_site=0, *, bias=True):
    """Batch one, stride one, valid convolution (spectral taps are listed separately)."""
    sites = math.prod(hw) - dropped_sites
    weights = cout * (cin // groups) * math.prod(kernel)
    return {
        'operator': name, 'source': source, 'target': target, 'output_chw': [cout, *hw],
        'input_channels': cin, 'kernel_hw': list(kernel), 'groups': groups,
        'stride_hw': [1, 1], 'padding_hw': [0, 0], 'sites_executed': sites,
        'weight_count': weights, 'bias_count': cout if bias else 0,
        'macs': sites * weights, 'aux_operations': sites * auxiliary_per_site,
    }


def operators(h, w, *, reuse=False):
    """Count the reference graph, including the fine convolution before its crop."""
    if not (1 <= h <= CORE and 1 <= w <= CORE):
        raise ValueError('core dimensions must lie in 1..32')
    padded = (h + 6, w + 6)
    fine = (h + 4, w + 4)
    coarse = (h + 2, w + 2)
    core = (h, w)
    rows = []
    for name, width in (('fine', 3), ('coarse', 5)):
        # Taps share one coefficient at each offset over all bands.
        # PyTorch pads along wavelength and executes each masked tap at every band.
        mask_and_select_ops = sum(abs(offset) + 2
                                  for offset in range(-(width // 2), width // 2 + 1))
        rows.append({
            'operator': f'spectral_{name}', 'source': 'masked_input',
            'target': f'spectral_{name}', 'output_chw': [224, *padded],
            'kernel_bands': width, 'stride_bands': 1, 'padding_bands': width // 2,
            'weight_count': width, 'bias_count': 0,
            'sites_executed': math.prod(padded), 'macs': width * 224 * math.prod(padded),
            'aux_operations': 224 * mask_and_select_ops * math.prod(padded),
        })
        rows.append(operator(f'project_{name}', f'spectral_{name}', f'projection_{name}',
                             224, 16, padded, dropped_sites=6 * padded[0] if reuse else 0))
    rows.extend([
        operator('spatial_fine', 'projection_fine', 'spatial_fine', 16, 16, fine, (3, 3), 16),
        operator('spatial_coarse', 'projection_coarse', 'spatial_coarse', 16, 16, coarse, (5, 5), 16),
        operator('q', 'cropped_spatial_fine', 'q', 16, 8, core),
        operator('k', 'gated_spatial_coarse', 'k', 16, 8, coarse),
        operator('v', 'gated_spatial_coarse', 'v', 16, 8, coarse),
    ])
    for name, source, channels in (
        ('qk', 'q and 3x3 k', 9),
        ('av', 'probabilities and 3x3 v', 8),
    ):
        rows.append({
            'operator': name, 'source': source, 'target': name,
            'output_chw': [channels, *core], 'neighborhood_hw': [3, 3],
            'weight_count': 0, 'bias_count': 0, 'sites_executed': h * w,
            'macs': h * w * 9 * 8, 'aux_operations': 0,
        })
    rows.extend([
        operator('attention_out', 'av', 'attention_out', 8, 16, core),
        operator('decoder', 'fusion', 'signed_correction', 16, 224, core),
    ])
    for row in rows:
        row.update(value_bits=32, weight_bits=32 if row['weight_count'] else None,
                   bias_bits=32 if row['bias_count'] else None, accumulator_bits=32,
                   scale_bits=0)
    aux = {
        'input_clear': 224 * math.prod(padded),
        'any_valid_band': 223 * math.prod(padded),
        'projection_relu_and_gate': 4 * 16 * math.prod(padded),
        'spatial_relu': 16 * (math.prod(fine) + math.prod(coarse)),
        'spatial_valid_gate': 16 * (h * w + math.prod(coarse)),
        'attention_scale_and_masks': h * w * (9 * 4 + 8),
        'attention_gate_and_fusion': h * w * 16 * 2,
        'mask_correction_and_residual_add_and_copy': h * w * 224 * 3,
    }
    return rows, aux


def packed_bytes(values, bits):
    return math.ceil(values * bits / 8)


def row_transfer(rows, cols, bits):
    return rows * DDR_LINE_BYTES * math.ceil(packed_bytes(cols, bits) / DDR_LINE_BYTES)


def tile(h, w, *, reuse=False):
    rows, aux = operators(h, w, reuse=reuse)
    macs = sum(row['macs'] for row in rows)
    # No overlap across stages in the arithmetic scenario. Bias adds are separate
    # work; activation and mask costs are included. This is not a stall bound.
    cycles = sum(math.ceil(row['macs'] / MACS_PER_CYCLE) + math.ceil(
        (row['aux_operations'] + row['sites_executed'] * row['bias_count']) / AUX_PER_CYCLE)
        for row in rows)
    cycles += sum(math.ceil(operations / AUX_PER_CYCLE) for operations in aux.values())
    cycles += SOFTMAX_CYCLES * h * w
    traffic = {
        'input_f32': row_transfer(h + 6, (w + 6) * 224, 32),
        'input_mask': row_transfer(h + 6, (w + 6) * 224, 1),
        'descriptor': DDR_LINE_BYTES,
        'output_f32': row_transfer(h, w * 224, 32),
        'output_mask': row_transfer(h, w * 224, 1),
        'quality_record_allowance': DDR_LINE_BYTES,
    }
    return {
        'core_hw': [h, w], 'input_hw': [h + 6, w + 6],
        'operators': rows, 'graph_aux_operations': aux, 'dense_softmax_vectors': h * w,
        'macs': macs, 'macs_per_core_spectrum': macs / (h * w),
        'serial_compute_cycles_scenario': cycles, 'traffic_bytes': traffic,
        'ddr_read_bytes': traffic['input_f32'] + traffic['input_mask'] + traffic['descriptor'],
        'ddr_write_bytes': traffic['output_f32'] + traffic['output_mask'] + traffic['quality_record_allowance'],
    }


def buffer(name, words, bits, *, copies=1, packed_per_address=1):
    """Conservative independent simple-dual-port 512x72 RAMB36E1 banks, ECC off.

    A logical word spans adjacent width banks. Deeper memories cascade banks.
    Separate copies increase read ports and charge every copy in the ledger.
    """
    depth = math.ceil(words / packed_per_address)
    port_bits = bits * packed_per_address
    return {
        'name': name, 'words': words, 'bits_per_word': bits, 'read_port_copies': copies,
        'packed_per_address': packed_per_address, 'addresses': depth, 'port_bits': port_bits,
        'logical_bytes_per_copy': packed_bytes(words, bits),
        'ramb36e1': math.ceil(depth / 512) * math.ceil(port_bits / 72) * copies,
    }


def buffers(h, w, schedule, *, pack_fp32=False):
    p_w = w + 6
    streamed = schedule == 'folded_rows'
    def allocate(name, words, bits):
        return buffer(name, words, bits, packed_per_address=2 if pack_fp32 and bits == 32 else 1)

    rows = [
        # Scalar-wide banks are intentionally explicit. Multi-lane banking or packing
        # and data broadcast can change the count, so each row is an allocator scenario.
        allocate('weights_and_biases', 12_144, 32),
        allocate('input_samples', (7 if streamed else h + 6) * p_w * 224, 32),
        allocate('input_masks_packed_across_bands', (7 if streamed else h + 6) * p_w, 224),
        allocate('raw_bypass_samples', (1 if streamed else h) * w * 224, 32),
        allocate('aligned_output_masks_packed_across_bands', (1 if streamed else h) * w, 224),
        allocate('fine_projection', (3 if streamed else h + 6) * p_w * 16, 32),
        allocate('coarse_projection', (5 if streamed else h + 6) * p_w * 16, 32),
        allocate('fine_features_or_delayed_row', (3 if streamed else h + 4) * (w + 4) * 16, 32),
        allocate('coarse_features', (1 if streamed else h + 2) * (w + 2) * 16, 32),
        allocate('k_and_v', (3 if streamed else h + 2) * (w + 2) * 16, 32),
        allocate('q_and_fusion', (1 if streamed else h) * w * 24, 32),
        allocate('attention_logits_probabilities', (1 if streamed else h) * w * 18, 32),
        allocate('output_samples', (1 if streamed else h) * w * 224, 32),
        allocate('dma_read_fifo', 512, 72),
        allocate('dma_write_fifo', 512, 72),
    ]
    if schedule == 'left_reuse':
        rows += [allocate('left_pre_relu_projection_suffixes', (h + 6) * 6 * 32, 32)]
    return {
        'core_hw': [h, w], 'simultaneous_buffer_scenario': rows,
        'logical_bytes': sum(row['logical_bytes_per_copy'] * row['read_port_copies'] for row in rows),
        'ramb36e1': sum(row['ramb36e1'] for row in rows),
    }


def summarize(tiles):
    pixels = sum(math.prod(t['core_hw']) for t in tiles)
    macs = sum(t['macs'] for t in tiles)
    compute = sum(t['serial_compute_cycles_scenario'] for t in tiles)
    read = sum(t['ddr_read_bytes'] for t in tiles)
    write = sum(t['ddr_write_bytes'] for t in tiles)
    compute_seconds = compute / CLOCK_HZ
    reader_seconds = read / (SEPARATE_IO_MBPS[0] * 1e6)
    writer_seconds = write / (SEPARATE_IO_MBPS[1] * 1e6)
    return {
        'tiles': len(tiles), 'spectra': pixels, 'macs': macs, 'macs_per_spectrum': macs / pixels,
        'cycles_scenario': compute, 'max_tile_cycles_scenario': max(t['serial_compute_cycles_scenario'] for t in tiles),
        'compute_spectra_per_second_scenario': pixels * CLOCK_HZ / compute,
        'read_bytes': read, 'write_bytes': write,
        'mbps_at_7368_spectra_per_second': {
            'read': read / pixels * 7368 / 1e6, 'write': write / pixels * 7368 / 1e6,
        },
        'harness_rate_concurrent_transfer_only_spectra_per_second_scenario': pixels / max(
            reader_seconds, writer_seconds),
        'serialized_compute_and_harness_rate_io_spectra_per_second_scenario': pixels / (
            compute_seconds + reader_seconds + writer_seconds),
        'one_mac_per_cycle_no_other_work_spectra_per_second_ceiling': pixels * CLOCK_HZ / macs,
    }


def run():
    fi.check_model_source()
    widths = [32] * 19 + [6]
    scenarios = {}
    for schedule in ('dense', 'left_reuse', 'folded_rows'):
        strip = [tile(32, w, reuse=schedule == 'left_reuse' and i > 0)
                 for i, w in enumerate(widths)]
        scenarios[schedule] = {
            'full_tile': strip[1], 'full_first_tile': strip[0],
            'right_tail_x608': strip[-1], 'bottom_right_example': tile(5, 6, reuse=schedule == 'left_reuse'),
            'one_pixel_corner_example': tile(1, 1, reuse=schedule == 'left_reuse'),
            'scene_strip_32x614': summarize(strip),
            'tail_pair': summarize(strip[-2:]),
            'storage': buffers(32, 32, schedule),
        }
    scenarios['folded_rows']['packed_storage'] = buffers(32, 32, 'folded_rows', pack_fp32=True)
    full = scenarios['dense']['full_tile']['operators']
    return {
        'model_source_git_blob': fi.MODEL_BLOB, 'contract': 'fp32-dev-v1',
        'evidence': 'analytical scenarios; no synthesis, DUT cycles or board measurements',
        'weights': sum(row['weight_count'] for row in full),
        'biases': sum(row['bias_count'] for row in full),
        'assumptions': {
            'clock_hz': CLOCK_HZ, 'effective_scalar_macs_per_cycle': MACS_PER_CYCLE,
            'aux_scalar_ops_per_cycle': AUX_PER_CYCLE, 'softmax_cycles_per_vector': SOFTMAX_CYCLES,
            'ddr_line_bytes': DDR_LINE_BYTES, 'stored_value_bits': 32, 'mask_bits': 1,
            'device_total_ramb36e1_before_reserve': 135,
            'collaborator_reported_harness_mbps_read_write': list(SEPARATE_IO_MBPS),
            'historical_modeled_harness_mask_inclusive_mbps': 85.24,
            'planning_spectra_per_second': 7368,
        },
        'excluded_or_unresolved': [
            'Radiometric preprocessing, noise estimation, quality computation and quantizer costs have no frozen graph.',
            'DDR charges rounded padded sample/mask rows, aligned descriptor and quality allowances, and full output masks. No intermediate spills are charged; on-chip feasibility must be demonstrated.',
            'Folded rows assume sliding-window register taps, serial BRAM reads, weight broadcast, and a stalled input while the current output row drains. The compute issue-rate scenario does not prove these ports can sustain it.',
            'Two FP32 values can occupy one 72-bit address with ECC off; serial access needs lane extraction and paired writes or a write-enable plan.',
            'Controller/MIG, placement, banking fan-out, FIFOs beyond the stated allowance, routing reserves and calibrated integer widths are unresolved.',
        ],
        'schedules': scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
