"""CPU checks for task classification, interval precision and overlap."""

import tempfile
import unittest
from pathlib import Path

from profile_intervals import inspect


class IntervalsTest(unittest.TestCase):
    def run_csv(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kernel_details.csv"
            path.write_text("Name,Type,Duration(us),Start Time(us),Device_id,Accelerator Core\n" + rows)
            return inspect(path)

    def test_control_task_overlap_and_core_groups(self):
        result = self.run_csv(
            "HcclLaunchAicpuKernel,HcclLaunchAicpuKernel,100,0,0,AI_CPU\n"
            "Matmul,Matmul,70,20,0,AI_CORE\n"
            "hcom_allReduce_1,hcom_allReduce,20,40,0,COMM\n"
        )[0]
        self.assertEqual(result["hccl_launch_only_ms"], 0.03)
        self.assertEqual(result["hccl_launch_overlap_other_ms"], 0.07)
        self.assertEqual(result["all_task_union_ms"], 0.1)
        self.assertEqual(result["name_groups"]["hcom_named"]["calls"], 1)
        self.assertEqual(result["core_groups"]["AI_CPU"]["sum_ms"], 0.1)
        self.assertEqual(result["top_other_task_shapes"][0]["type"], "Matmul")

    def test_epoch_precision_and_device_separation(self):
        results = self.run_csv(
            "HcclLaunchAicpuKernel,X,0.1,1796061170557598.740,0,AI_CPU\n"
            "Matmul,Matmul,0.1,1796061170557598.790,0,AI_CORE\n"
            "Matmul,Matmul,10,0,1,AI_CORE\n"
        )
        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[0]["all_task_union_ms"], 0.00015)
        self.assertAlmostEqual(results[0]["hccl_launch_only_ms"], 0.00005)
        self.assertEqual(results[1]["name_groups"]["other_tasks"]["sum_ms"], 0.01)

    def test_no_launcher_and_invalid_time(self):
        result = self.run_csv("Matmul,Matmul,10,0,0,AI_CORE\n")[0]
        self.assertEqual(result["hccl_launch_only_ms"], 0)
        for row in ("Matmul,X,nan,0,0,X\n", "Matmul,X,1,NaN,0,X\n"):
            with self.assertRaises(ValueError):
                self.run_csv(row)


if __name__ == "__main__":
    unittest.main()
