| Variant | ffpp_test | ffpp_faceshifter | celebdf | dfdcp | dfdc | wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| A0 unpaired base | 0.940 | 0.777 | 0.874 | 0.813 | 0.787 | 0.921 | 0.585 | 0.566 |
| A1 + pairing | 0.951 | 0.777 | 0.859 | 0.833 | 0.787 | 0.922 | 0.613 | 0.569 |
| A2 + reconstruction negatives | 0.941 | 0.750 | 0.873 | 0.816 | 0.752 | 0.932 | 0.489 | 0.615 |
| A3 + identity erasure (global) | 0.933 | 0.722 | 0.872 | 0.835 | 0.763 | 0.923 | 0.636 | 0.642 |
| A4 + compression/resolution erasure | 0.931 | 0.728 | 0.865 | 0.797 | 0.736 | 0.906 | 0.553 | 0.620 |
| A5 + class-conditional (full method) | 0.935 | 0.723 | 0.867 | 0.812 | 0.755 | 0.923 | 0.629 | 0.635 |

Difference to A1 (percentage points):

| Variant | ffpp_test | ffpp_faceshifter | celebdf | dfdcp | dfdc | wild | aligned_224 | aligned_512 |
|---|---|---|---|---|---|---|---|---|
| A0 unpaired base | -1.1 | -0.0 | +1.5 | -2.0 | +0.0 | -0.1 | -2.8 | -0.2 |
| A2 + reconstruction negatives | -1.0 | -2.8 | +1.4 | -1.7 | -3.5 | +1.0 | -12.4 | +4.6 |
| A3 + identity erasure (global) | -1.8 | -5.5 | +1.3 | +0.2 | -2.3 | +0.1 | +2.3 | +7.3 |
| A4 + compression/resolution erasure | -2.0 | -4.9 | +0.6 | -3.6 | -5.1 | -1.7 | -6.0 | +5.1 |
| A5 + class-conditional (full method) | -1.6 | -5.5 | +0.8 | -2.1 | -3.2 | +0.1 | +1.6 | +6.7 |
