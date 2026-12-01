"""Physical GPU indices can differ from both party ranks and CUDA ordinals."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from party_network import v100_link_cutoffs


class RoutingTest(unittest.TestCase):
    parties = [{'gpu': 'uuid2'}, {'gpu': 'uuid0'}, {'gpu': 'uuid1'}]
    inventory = '\n'.join(f'{i}, uuid{i}, Tesla V100-SXM2-32GB' for i in range(3))
    topology = ('\t\x1b[4mGPU0 GPU1 GPU2 CPU Affinity\x1b[0m\n'
                'GPU0 X NV2 NV1 0-47\nGPU1 NV2 X NV2 0-47\nGPU2 NV1 NV2 X 0-47')

    def test_physical_order_and_mapped_signals(self):
        with patch('party_network.subprocess.check_output', side_effect=[self.inventory, self.topology]):
            self.assertEqual(v100_link_cutoffs(self.parties, {'P1-P3': '/ipc'}),
                             [[0, 458752, 0], [458752, 0, 196608], [0, 196608, 0]])

    def test_other_hardware(self):
        with patch('party_network.subprocess.check_output', return_value=self.inventory.replace('V100','A100')):
            self.assertEqual(v100_link_cutoffs(self.parties, {}), [[0]*3]*3)


if __name__ == '__main__':
    unittest.main()
