"""Write public OpenSSL KBKDF / AES test vectors for tests/mc/paired_masks_test.cu."""
import struct
import subprocess
import sys

lanes = int(sys.argv[2])
with open(sys.argv[1], "wb") as output:
    for base in (2**32 - 9, 2**64 - 1 - 8192):
        for edge in range(3):
            root = bytes([edge, *range(1, 16)])
            keys = root
            if lanes > 1:
                keys = subprocess.check_output([
                    "openssl", "kdf", "-binary", "-keylen", str(16 * lanes),
                    "-kdfopt", "mode:counter", "-kdfopt", "mac:CMAC",
                    "-kdfopt", "cipher:AES-128-CBC", "-kdfopt", "hexkey:" + root.hex(),
                    "-kdfopt", "salt:ABY3PRG", "KBKDF"])
            expected = bytearray(8192 * 16)
            for lane in range(lanes):
                indices = [i for i in range(8192) if (base + i) // 128 % lanes == lane]
                counters = b"".join(struct.pack("<QQ", base + i, 0) for i in indices)
                key = keys[16*lane:16*(lane+1)]
                stream = subprocess.check_output(["openssl", "enc", "-aes-128-ecb", "-nopad",
                                                  "-nosalt", "-K", key.hex()], input=counters)
                for j, i in enumerate(indices):
                    expected[16*i:16*(i+1)] = stream[16*j:16*(j+1)]
            output.write(expected)
