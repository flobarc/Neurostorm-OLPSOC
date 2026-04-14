import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from datasets.preprocessing_volume import read_data


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        load_root = root / "load"
        save_root = root / "save"
        load_root.mkdir()
        save_root.mkdir()

        bold_name = "sub-olpsoc05_task-emp_run-1_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"
        mask_name = "sub-olpsoc05_task-emp_run-1_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz"

        data = np.random.randn(12, 14, 16, 6).astype(np.float32)
        mask = np.zeros((12, 14, 16), dtype=np.float32)
        mask[2:10, 3:12, 4:13] = 1.0

        bold_img = nib.Nifti1Image(data, np.eye(4))
        bold_img.header.set_zooms((2.0, 2.0, 2.0, 1.0))
        mask_img = nib.Nifti1Image(mask, np.eye(4))
        mask_img.header.set_zooms((2.0, 2.0, 2.0))

        nib.save(bold_img, load_root / bold_name)
        nib.save(mask_img, load_root / mask_name)

        read_data(
            "olpsoc",
            False,
            bold_name,
            str(load_root),
            str(save_root),
            "sample_run",
            1,
            scaling_method="z-norm",
        )

        frames = sorted((save_root / "sample_run").glob("frame_*.pt"))
        assert len(frames) == 8, f"Expected 8 frames after TR 1.0 -> 0.8 resampling, got {len(frames)}"

        x = torch.load(frames[0], map_location="cpu").float()
        assert tuple(x.shape) == (12, 14, 16, 1), f"Unexpected frame shape: {tuple(x.shape)}"
        assert not torch.isnan(x).any().item(), "Processed frame contains NaNs"
        assert (x == 0).any().item(), "Expected zero background after masking"
        assert (x < 0).any().item(), "Expected negative in-brain values after z-normalization"

        print("OLPSOC preprocessing self-test passed.")


if __name__ == "__main__":
    main()
