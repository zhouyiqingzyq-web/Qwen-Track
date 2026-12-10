"""Build the verified HOT2023 training and official-test manifests."""

import argparse
from pathlib import Path

from tools.build_manifest import main as build_one
from tools.merge_manifests import main as merge


DOMAINS = {'VIS': (16, 4, [0, 8, 15]),
           'RedNIR': (15, 4, [0, 7, 14]),
           'NIR': (25, 5, [0, 12, 24])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='HOT2023 root containing training and validation directories')
    parser.add_argument('--out-dir', type=Path, default=Path('manifests'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    for folder, role in [('training', 'train'), ('validation', 'test')]:
        if not (args.root / folder).is_dir():
            raise FileNotFoundError(args.root / folder)
        outputs = []
        for domain, (bands, mosaic_size, rgb_indices) in DOMAINS.items():
            source = args.root / folder
            hsi = source / f'HSI-{domain}'
            rgb = source / f'HSI-{domain}-FalseColor'
            if not hsi.is_dir() or not rgb.is_dir():
                raise FileNotFoundError(f'{hsi} or {rgb}')
            output = args.out_dir / 'hot2023' / f'{role}_{domain}.json'
            if output.exists() and not args.force:
                raise FileExistsError(f'{output} exists; pass --force to regenerate')
            build_one(['--root', str(hsi), '--rgb-root', str(rgb), '--out', str(output),
                       '--domain', domain, '--source-split', role, '--name-prefix', role + '_',
                       '--bands', str(bands), '--layout', 'mosaic', '--mosaic-size', str(mosaic_size),
                       '--mosaic-order', *[str(index) for index in range(bands)],
                       '--divisor', '255', '--normalization', 'frame_band_minmax_uint8',
                       '--rgb-indices', *[str(index) for index in rgb_indices],
                       '--frames', '*.png', '--rgb-frames', '*.jpg',
                       '--gt', 'groundtruth_rect.txt', '--delimiter', 'auto'])
            outputs.append(str(output))
        merged = args.out_dir / f'hot2023_{role}.json'
        merge([*outputs, '--out', str(merged), '--config', 'configs/hot.yaml']
              + (['--force'] if args.force else []))


if __name__ == '__main__':
    main()
