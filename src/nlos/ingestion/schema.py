"""Layout of the eWINE UWB LOS/NLOS dataset files.

Each of the seven CSV files has one header row and one sample per row: 15
metadata columns followed by the 1,016-tap CIR magnitude (``CIR0`` ... ``CIR1015``).
"""

FILE_NAMES = tuple(f"uwb_dataset_part{i}.csv" for i in range(1, 8))

LABEL_COLUMN = "NLOS"
METADATA_COLUMNS = (
    LABEL_COLUMN,
    "RANGE",
    "FP_IDX",
    "FP_AMP1",
    "FP_AMP2",
    "FP_AMP3",
    "STDEV_NOISE",
    "CIR_PWR",
    "MAX_NOISE",
    "RXPACC",
    "CH",
    "FRAME_LEN",
    "PREAM_LEN",
    "BITRATE",
    "PRFR",
)
CIR_LENGTH = 1016
CIR_COLUMNS = tuple(f"CIR{i}" for i in range(CIR_LENGTH))
EXPECTED_COLUMNS = METADATA_COLUMNS + CIR_COLUMNS
