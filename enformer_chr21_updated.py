from pathlib import Path
import gzip

import numpy as np
import torch
from enformer_pytorch import from_pretrained


# ============================================================
# SETTINGS
# ============================================================

WINDOW_SIZE = 196_608
STRIDE = WINDOW_SIZE
FASTA_PATTERN = "sequence of chr. 21*"
MODEL_NAME = "EleutherAI/enformer-official-rough"

# Change this if your FASTA file is stored somewhere else.
DESKTOP_LOCATIONS = [
    Path.home() / "OneDrive" / "Desktop",
    Path.home() / "Desktop",
]


# ============================================================
# FUNCTION 1: LOAD FASTA
# ============================================================

def load_fasta(fasta_path, chrom=None, start=None, end=None):
    """
    Read sequence(s) from a FASTA or gzipped FASTA file.

    Coordinates are 1-based and inclusive:
        start=1, end=10 returns the first 10 bases.

    Returns:
        - A dictionary {header: sequence} if chrom is None.
        - A sequence string if chrom is specified.
    """
    fasta_path = Path(fasta_path)

    if not fasta_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    opener = gzip.open if fasta_path.suffix.lower() == ".gz" else open

    sequences = {}
    current_header = None
    current_parts = []

    with opener(fasta_path, "rt", encoding="utf-8") as fasta:
        for line_number, line in enumerate(fasta, start=1):
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if current_header is not None:
                    sequences[current_header] = "".join(current_parts)

                current_header = line[1:].strip()
                if not current_header:
                    raise ValueError(
                        f"Empty FASTA header on line {line_number}."
                    )
                current_parts = []

            else:
                if current_header is None:
                    raise ValueError(
                        "This does not look like a FASTA file: "
                        "sequence data appeared before the first '>' header."
                    )

                current_parts.append(line.upper())

    if current_header is not None:
        sequences[current_header] = "".join(current_parts)

    if not sequences:
        raise ValueError("No FASTA sequences were found.")

    # Accept standard DNA letters and IUPAC ambiguity codes.
    # Non-ACGT symbols are represented by zero-valued channels during
    # one-hot encoding, matching Enformer's convention for N.
    allowed = set("ACGTRYSWKMBDHVN")

    for header, sequence in sequences.items():
        invalid = set(sequence) - allowed
        if invalid:
            raise ValueError(
                f"Unexpected character(s) in sequence '{header}': "
                f"{sorted(invalid)}"
            )

    if chrom is None:
        if start is not None or end is not None:
            raise ValueError(
                "Specify chrom when requesting a coordinate range."
            )
        return sequences

    matches = [
        sequence
        for header, sequence in sequences.items()
        if header == chrom or header.split()[0] == chrom
    ]

    if not matches:
        raise KeyError(
            f"Chromosome/record '{chrom}' was not found in the FASTA file."
        )

    sequence = matches[0]

    if start is None and end is None:
        return sequence

    if start is not None and start < 1:
        raise ValueError("start must be 1 or greater.")

    if end is not None and end < 1:
        raise ValueError("end must be 1 or greater.")

    if start is not None and end is not None and end < start:
        raise ValueError("end must be greater than or equal to start.")

    # Convert 1-based inclusive coordinates to Python's 0-based slicing.
    start_index = (start - 1) if start is not None else 0
    return sequence[start_index:end]


# ============================================================
# FUNCTION 2: SPLIT SEQUENCE INTO WINDOWS
# ============================================================

def slice_windows(sequence, window_size=WINDOW_SIZE, stride=STRIDE):
    """
    Split a DNA sequence into fixed-size windows.

    Returns a list of:
        (window_sequence, global_start, global_end)

    Coordinates are 1-based and inclusive.
    The final short window is padded with N characters.
    global_end excludes the padding.
    """
    if window_size <= 0:
        raise ValueError("window_size must be greater than 0.")

    if stride <= 0:
        raise ValueError("stride must be greater than 0.")

    if stride > window_size:
        raise ValueError(
            "stride must not exceed window_size, or sequence regions are skipped."
        )

    if not sequence:
        raise ValueError("Cannot create windows from an empty sequence.")

    windows = []

    for i in range(0, len(sequence), stride):
        actual_chunk = sequence[i:i + window_size]
        padded_chunk = actual_chunk.ljust(window_size, "N")

        global_start = i + 1
        global_end = i + len(actual_chunk)

        windows.append((padded_chunk, global_start, global_end))

    return windows


# ============================================================
# FUNCTION 3: ONE-HOT ENCODING
# ============================================================

def one_hot_encode(dna_string):
    """
    Convert a DNA string into a NumPy one-hot array.

    IMPORTANT:
        Returns shape (sequence_length, 4), i.e. (L, 4).

        enformer-pytorch accepts one-hot input in this layout and
        rearranges it internally to the Conv1d layout (batch, 4, L).

    A = [1, 0, 0, 0]
    C = [0, 1, 0, 0]
    G = [0, 0, 1, 0]
    T = [0, 0, 0, 1]

    N and other accepted ambiguity codes are represented as [0, 0, 0, 0].
    """
    if not isinstance(dna_string, str):
        raise TypeError("dna_string must be a string.")

    dna_string = dna_string.upper()

    allowed = set("ACGTRYSWKMBDHVN")
    invalid = set(dna_string) - allowed

    if invalid:
        raise ValueError(
            f"Unexpected DNA character(s): {sorted(invalid)}"
        )

    # Lookup table: ASCII character code -> four nucleotide channels.
    lookup = np.zeros((256, 4), dtype=np.float32)

    lookup[ord("A")] = [1, 0, 0, 0]
    lookup[ord("C")] = [0, 1, 0, 0]
    lookup[ord("G")] = [0, 0, 1, 0]
    lookup[ord("T")] = [0, 0, 0, 1]

    # Convert DNA string to an array of ASCII character codes.
    try:
        dna_array = np.frombuffer(
            dna_string.encode("ascii"),
            dtype=np.uint8
        )
    except UnicodeEncodeError as error:
        raise ValueError("DNA sequence must contain ASCII characters only.") from error

    # Output shape is (L, 4), NOT (4, L).
    encoded = lookup[dna_array]

    return encoded


# ============================================================
# FIND AND LOAD THE CHROMOSOME 21 FASTA FILE
# ============================================================

desktop = next(
    (folder for folder in DESKTOP_LOCATIONS if folder.is_dir()),
    None
)

if desktop is None:
    raise FileNotFoundError(
        "Could not find a Desktop folder. Checked:\n"
        + "\n".join(str(folder) for folder in DESKTOP_LOCATIONS)
        + "\nUpdate DESKTOP_LOCATIONS in the settings section."
    )

candidates = sorted(desktop.glob(FASTA_PATTERN))

if not candidates:
    raise FileNotFoundError(
        f"No file beginning '{FASTA_PATTERN}' was found in: {desktop}"
    )

fasta_file = candidates[0]

print("Reading FASTA file:", fasta_file)

# Load all FASTA records.
records = load_fasta(fasta_file)

# Use the first FASTA record as the chromosome sequence.
header = next(iter(records))
chr21_sequence = records[header]

print("Header:", header)
print("Sequence length:", len(chr21_sequence))
print("First 50 bases:", chr21_sequence[:50])


# ============================================================
# FUNCTION 2: CREATE WINDOWS
# ============================================================

windows = slice_windows(
    chr21_sequence,
    window_size=WINDOW_SIZE,
    stride=STRIDE
)

print("\n========== FUNCTION 2 OUTPUT ==========")
print("Number of windows:", len(windows))
print(
    "First window coordinates:",
    windows[0][1],
    "-",
    windows[0][2]
)
print("First window length:", len(windows[0][0]))
print("First window sequence:", windows[0][0][:50])


# ============================================================
# FUNCTION 3: ENCODE WINDOWS
# ============================================================

encoded_windows = []

for window_sequence, global_start, global_end in windows:
    encoded = one_hot_encode(window_sequence)
    encoded_windows.append(encoded)

print("\n========== FUNCTION 3 OUTPUT ==========")
print("Total encoded windows:", len(encoded_windows))
print("Encoded window shape:", encoded_windows[0].shape)
print("Data type:", encoded_windows[0].dtype)

# The expected shape is (196608, 4).
if encoded_windows[0].shape != (WINDOW_SIZE, 4):
    raise RuntimeError(
        "Unexpected one-hot shape. "
        f"Expected {(WINDOW_SIZE, 4)}, got {encoded_windows[0].shape}."
    )

# Choose how many nucleotide positions to display.
number_of_positions = 10

print(f"\nFirst {number_of_positions} encoded positions:")
# Rows are nucleotide positions; columns are A, C, G, T.
print(encoded_windows[0][:number_of_positions, :])


# ============================================================
# FUNCTION 4: PREDICT ONE DNA WINDOW WITH ENFORMER
# ============================================================

def predict_window(model, one_hot_array, device):
    """
    Run Enformer on one one-hot encoded DNA window.

    Input:
        one_hot_array: NumPy array or PyTorch tensor, shape (L, 4)
                       or (1, L, 4).
        device:        'cuda' or 'cpu'.

    Returns:
        Human-track predictions as a NumPy array, normally
        shape (896, 5313) for the pretrained Enformer model.
    """
    device = torch.device(device)

    # Convert NumPy input to a PyTorch tensor.
    if isinstance(one_hot_array, np.ndarray):
        tensor = torch.from_numpy(one_hot_array)
    elif isinstance(one_hot_array, torch.Tensor):
        tensor = one_hot_array
    else:
        raise TypeError(
            "one_hot_array must be a NumPy array or PyTorch tensor."
        )

    # Add batch dimension if input is (L, 4).
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)

    # enformer-pytorch expects (batch, sequence_length, 4).
    # Its internal model rearranges this to (batch, 4, sequence_length)
    # before applying Conv1d. Do NOT transpose the input here.
    if tensor.ndim != 3 or tensor.shape[-1] != 4:
        raise ValueError(
            "Expected input shape (L, 4) or (1, L, 4). "
            f"Received: {tuple(tensor.shape)}"
        )

    if tensor.shape[1] != WINDOW_SIZE:
        raise ValueError(
            f"Pretrained Enformer expects a sequence length of {WINDOW_SIZE}. "
            f"Received {tensor.shape[1]}."
        )

    print("Input tensor shape passed to Enformer:", tuple(tensor.shape))

    # Move input to the selected device and use float32.
    tensor = tensor.to(
        device=device,
        dtype=torch.float32
    )

    model.eval()

    # Select the human output head.
    with torch.inference_mode():
        human_output = model(tensor, head="human")

    predictions = human_output.detach().cpu().numpy()

    # Remove batch dimension: (1, 896, 5313) -> (896, 5313).
    if predictions.ndim == 3 and predictions.shape[0] == 1:
        predictions = predictions[0]

    return predictions


print("\nFunction 4 successfully defined.")


# ============================================================
# LOAD PRETRAINED ENFORMER MODEL
# ============================================================

print("\nLoading pretrained Enformer model...")

model = from_pretrained(MODEL_NAME)
model.eval()

# Use NVIDIA CUDA if available; otherwise use CPU.
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)

print("Enformer model loaded successfully!")
print("Device:", device)


# ============================================================
# PREDICT USING THE FIRST ENCODED WINDOW
# ============================================================

predictions = predict_window(
    model,
    encoded_windows[0],
    device
)


# ============================================================
# DISPLAY FUNCTION 4 RESULTS
# ============================================================

print("\n========== FUNCTION 4 OUTPUT ==========")
print("Prediction shape:", predictions.shape)
print("Prediction data type:", predictions.dtype)

print("\nFirst 5 prediction bins and first 10 human tracks:")
print(predictions[:5, :10])


# ============================================================
# FUNCTION 5: EXTRACT ENHANCER SCORES
# ============================================================

def extract_enhancer_scores(
    raw_predictions,
    model_type="enformer",
    track_names=None,
    metadata_path=None
):
    """
    Extract enhancer-associated signals from Enformer predictions.

    INPUT:
        raw_predictions : NumPy array or PyTorch tensor
                          Shape: (896, 5313)

        model_type      : "enformer"

        track_names     : Optional list of track names.

        metadata_path   : Optional path to targets_human.txt.

    OUTPUT:
        1D NumPy array containing one enhancer-associated
        score per prediction bin.

        Expected shape: (896,)
    """

    import csv
    import urllib.request
    from pathlib import Path

    # --------------------------------------------------------
    # STEP 1: VALIDATE MODEL TYPE
    # --------------------------------------------------------

    model_type = str(model_type).strip().lower()

    if model_type == "sei":
        raise NotImplementedError(
            "Your current script loads Enformer, not Sei. "
            "Sei requires a separate model and prediction pipeline."
        )

    if model_type != "enformer":
        raise ValueError(
            "model_type must be 'enformer'."
        )

    # --------------------------------------------------------
    # STEP 2: CONVERT PREDICTIONS TO NUMPY
    # --------------------------------------------------------

    if isinstance(raw_predictions, torch.Tensor):

        predictions = (
            raw_predictions.detach().cpu().numpy()
        )

    else:

        predictions = np.asarray(raw_predictions)

    # Remove batch dimension if present.
    # (1, 896, 5313) -> (896, 5313)

    if predictions.ndim == 3 and predictions.shape[0] == 1:

        predictions = predictions[0]

    if predictions.ndim != 2:

        raise ValueError(
            "Expected predictions with shape "
            "(bins, tracks) or (1, bins, tracks). "
            f"Received: {predictions.shape}"
        )

    if predictions.shape[0] == 0 or predictions.shape[1] == 0:

        raise ValueError("Predictions array is empty.")

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Predictions contain NaN or infinite values."
        )

    # --------------------------------------------------------
    # STEP 3: LOAD ENFORMER TRACK NAMES
    # --------------------------------------------------------

    if track_names is None:

        # Official Basenji human track annotation file.
        metadata_url = (
            "https://raw.githubusercontent.com/"
            "calico/basenji/0.5/"
            "manuscripts/cross2020/targets_human.txt"
        )

        if metadata_path is None:

            # Save metadata locally so it only needs
            # to be downloaded once.

            cache_folder = (
                Path.home() / ".cache" / "enformer"
            )

            cache_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            metadata_file = (
                cache_folder / "targets_human.txt"
            )

            if not metadata_file.exists():

                print(
                    "\nDownloading Enformer track annotations..."
                )

                try:

                    with urllib.request.urlopen(
                        metadata_url,
                        timeout=30
                    ) as response:

                        metadata_file.write_bytes(
                            response.read()
                        )

                except Exception as error:

                    raise RuntimeError(
                        "Could not download track annotations. "
                        "Download targets_human.txt manually "
                        "and provide its location using "
                        "metadata_path."
                    ) from error

        else:

            metadata_file = Path(metadata_path).expanduser()

            if not metadata_file.is_file():

                raise FileNotFoundError(
                    f"Metadata file not found: {metadata_file}"
                )

        # Read the tab-separated annotation file.

        try:

            with metadata_file.open(
                "r",
                encoding="utf-8",
                newline=""
            ) as file:

                reader = csv.DictReader(
                    file,
                    delimiter="\t"
                )

                if (
                    not reader.fieldnames
                    or not {"index", "description"}.issubset(
                        reader.fieldnames
                    )
                ):

                    raise ValueError(
                        "Metadata must contain index and description columns."
                    )

                indexed_names = []

                for row in reader:

                    indexed_names.append(
                        (
                            int(row["index"]),
                            row["description"].strip()
                        )
                    )

        except (OSError, UnicodeError, csv.Error, KeyError, TypeError, ValueError) as error:

            raise ValueError(
                f"Could not read valid track metadata: {metadata_file}"
            ) from error

        # Ensure metadata follows the correct output-track order.

        indexed_names.sort(
            key=lambda item: item[0]
        )

        actual_indices = [
            index for index, name in indexed_names
        ]

        if actual_indices != list(range(len(indexed_names))):

            raise ValueError(
                "Track metadata indices are not continuous from zero."
            )

        track_names = [
            name for index, name in indexed_names
        ]

    else:

        track_names = [
            str(name) for name in track_names
        ]

    # Verify that track names correspond to prediction columns.

    if len(track_names) != predictions.shape[1]:

        raise ValueError(
            f"Track-name count: {len(track_names)}. "
            f"Prediction track count: {predictions.shape[1]}. "
            "Make sure you are using human Enformer metadata."
        )

    # --------------------------------------------------------
    # STEP 4: IDENTIFY ENHANCER-ASSOCIATED TRACKS
    # --------------------------------------------------------

    keywords = (
        "H3K27AC",
        "DNASE",
        "ATAC"
    )

    selected_indices = []

    for index, track_name in enumerate(track_names):

        track_name_upper = track_name.upper()

        if any(
            keyword in track_name_upper
            for keyword in keywords
        ):

            selected_indices.append(index)

    if not selected_indices:

        raise ValueError(
            "No H3K27ac, DNase, or ATAC tracks found."
        )

    # --------------------------------------------------------
    # STEP 5: EXTRACT SELECTED TRACKS
    # --------------------------------------------------------

    enhancer_predictions = predictions[
        :,
        selected_indices
    ]

    # --------------------------------------------------------
    # STEP 6: AVERAGE SELECTED TRACKS PER BIN
    # --------------------------------------------------------

    enhancer_scores = np.mean(
        enhancer_predictions,
        axis=1,
        dtype=np.float64
    ).astype(np.float32)

    # --------------------------------------------------------
    # STEP 7: DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== FUNCTION 5 OUTPUT ==========")

    print(
        "Total prediction bins:",
        predictions.shape[0]
    )

    print(
        "Total Enformer tracks:",
        predictions.shape[1]
    )

    print(
        "Selected enhancer-associated tracks:",
        len(selected_indices)
    )

    print(
        "H3K27ac tracks:",
        sum(
            "H3K27AC" in track_names[i].upper()
            for i in selected_indices
        )
    )

    print(
        "DNase tracks:",
        sum(
            "DNASE" in track_names[i].upper()
            for i in selected_indices
        )
    )

    print(
        "ATAC tracks:",
        sum(
            "ATAC" in track_names[i].upper()
            for i in selected_indices
        )
    )

    print(
        "Enhancer score shape:",
        enhancer_scores.shape
    )

    print("\nFirst 10 enhancer scores:")

    print(enhancer_scores[:10])

    return enhancer_scores

# ============================================================
# APPLY FUNCTION 5
# ============================================================

enhancer_scores = extract_enhancer_scores(
    raw_predictions=predictions,
    model_type="enformer"
)


# ============================================================
# FUNCTION 6: THRESHOLD ENHANCER SCORES
# ============================================================

def threshold_scores(
    scores,
    bin_size=128,
    percentile=90,
    min_score=None
):
    """
    Identify high-scoring candidate enhancer bins.

    INPUT:
        scores      : 1D NumPy array from Function 5.
        bin_size    : Size of each prediction bin in base pairs.
                      Default = 128 for Enformer.
        percentile  : Threshold percentile.
                      Default = 90 (approximately top 10%).
        min_score   : Optional minimum absolute score.

    OUTPUT:
        hit_indices : Indices of candidate enhancer bins.
        hit_mask    : Boolean array identifying candidate bins.
        threshold   : Final threshold used.

    """

    # --------------------------------------------------------
    # STEP 1: CONVERT INPUT INTO NUMPY ARRAY
    # --------------------------------------------------------

    if isinstance(scores, torch.Tensor):

        scores = scores.detach().cpu().numpy()

    scores = np.asarray(scores, dtype=np.float64)

    # --------------------------------------------------------
    # STEP 2: VALIDATE INPUT
    # --------------------------------------------------------

    if scores.ndim != 1:

        raise ValueError(
            "Expected a 1D array of enhancer scores. "
            f"Received shape: {scores.shape}"
        )

    if scores.size == 0:

        raise ValueError("Enhancer scores array is empty.")

    if not np.isfinite(scores).all():

        raise ValueError(
            "Scores contain NaN or infinite values."
        )

    if (
        isinstance(bin_size, bool)
        or not isinstance(bin_size, (int, np.integer))
        or bin_size <= 0
    ):

        raise ValueError(
            "bin_size must be a positive integer."
        )

    if not np.isfinite(percentile) or not 0 <= percentile <= 100:

        raise ValueError(
            "Percentile must be between 0 and 100."
        )

    if min_score is not None:

        if not np.isfinite(min_score):

            raise ValueError(
                "min_score must be a finite number."
            )

        min_score = float(min_score)

    # --------------------------------------------------------
    # STEP 3: CALCULATE PERCENTILE THRESHOLD
    # --------------------------------------------------------

    percentile_threshold = float(
        np.percentile(scores, percentile)
    )

    # --------------------------------------------------------
    # STEP 4: APPLY OPTIONAL ABSOLUTE SCORE FILTER
    # --------------------------------------------------------

    threshold = percentile_threshold

    if min_score is not None:

        threshold = max(
            percentile_threshold,
            min_score
        )

    # --------------------------------------------------------
    # STEP 5: CREATE BOOLEAN MASK
    # --------------------------------------------------------

    hit_mask = scores >= threshold

    # --------------------------------------------------------
    # STEP 6: EXTRACT INDICES OF HIT BINS
    # --------------------------------------------------------

    hit_indices = np.flatnonzero(hit_mask)

    # --------------------------------------------------------
    # STEP 7: DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== FUNCTION 6 OUTPUT ==========")

    print(
        "Total prediction bins:",
        len(scores)
    )

    print(
        "Bin size:",
        bin_size,
        "bp"
    )

    print(
        "Selected percentile:",
        percentile
    )

    print(
        "Percentile threshold:",
        percentile_threshold
    )

    print(
        "Final threshold:",
        threshold
    )

    print(
        "Total candidate enhancer bins:",
        len(hit_indices)
    )

    print(
        "Boolean mask shape:",
        hit_mask.shape
    )

    print("\nFirst 20 candidate enhancer bins:")

    for index in hit_indices[:20]:

        start_bp = index * bin_size
        end_bp = (index + 1) * bin_size

        print(
            f"Bin: {index} | "
            f"Relative position: {start_bp}-{end_bp} bp | "
            f"Score: {scores[index]:.6f}"
        )

    if len(hit_indices) == 0:

        print("No candidate enhancer bins found.")

    # --------------------------------------------------------
    # STEP 8: RETURN RESULTS
    # --------------------------------------------------------

    return hit_indices, hit_mask, threshold

# ============================================================
# APPLY FUNCTION 6
# ============================================================

hit_indices, hit_mask, enhancer_threshold = threshold_scores(
    scores=enhancer_scores,
    bin_size=128,
    percentile=90,
    min_score=None
)

# ============================================================
# FUNCTION 7: MERGE CANDIDATE ENHANCER BINS
# ============================================================

def merge_bins(
    hit_indices,
    scores,
    bin_size=128,
    max_gap=500,
    min_length=200,
    window_start=1,
    input_window_size=196608
):
    """
    Merge nearby high-scoring bins into candidate enhancer regions.

    INPUT:
        hit_indices        : Bin indices from Function 6.
        scores             : Enhancer scores from Function 5.
        bin_size           : Size of each prediction bin (128 bp).
        max_gap             : Maximum gap allowed between bins (bp).
        min_length          : Minimum merged region length (bp).
        window_start        : 1-based genomic start of the input window.
        input_window_size   : Original Enformer input length.

    OUTPUT:
        List of tuples:

        (genomic_start, genomic_end, max_score)

        Coordinates are 0-based and half-open.
    """

    # --------------------------------------------------------
    # STEP 1: CONVERT INPUTS TO NUMPY ARRAYS
    # --------------------------------------------------------

    if isinstance(scores, torch.Tensor):

        scores = scores.detach().cpu().numpy()

    scores = np.asarray(scores, dtype=np.float64)

    hit_indices = np.asarray(hit_indices)

    # --------------------------------------------------------
    # STEP 2: VALIDATE INPUTS
    # --------------------------------------------------------

    if scores.ndim != 1 or scores.size == 0:

        raise ValueError(
            "scores must be a non-empty 1D array."
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Scores contain NaN or infinite values."
        )

    if hit_indices.ndim != 1:

        raise ValueError(
            "hit_indices must be a 1D array."
        )

    if (
        isinstance(bin_size, bool)
        or not isinstance(bin_size, (int, np.integer))
        or bin_size <= 0
    ):

        raise ValueError("bin_size must be a positive integer.")

    if (
        isinstance(max_gap, bool)
        or not isinstance(max_gap, (int, np.integer))
        or max_gap < 0
    ):

        raise ValueError("max_gap must be a non-negative integer.")

    if (
        isinstance(min_length, bool)
        or not isinstance(min_length, (int, np.integer))
        or min_length <= 0
    ):

        raise ValueError("min_length must be a positive integer.")

    if (
        isinstance(window_start, bool)
        or not isinstance(window_start, (int, np.integer))
        or window_start < 1
    ):

        raise ValueError(
            "window_start must be a positive 1-based coordinate."
        )

    if (
        isinstance(input_window_size, bool)
        or not isinstance(input_window_size, (int, np.integer))
        or input_window_size <= 0
    ):

        raise ValueError(
            "input_window_size must be a positive integer."
        )

    if hit_indices.size == 0:

        print("\n========== FUNCTION 7 OUTPUT ==========")
        print("No candidate bins to merge.")
        return []

    if not np.issubdtype(hit_indices.dtype, np.integer):

        if (
            not np.issubdtype(hit_indices.dtype, np.number)
            or not np.isfinite(hit_indices).all()
            or not np.equal(
                hit_indices, np.floor(hit_indices)
            ).all()
        ):

            raise ValueError(
                "All hit indices must be integers."
            )

    hit_indices = hit_indices.astype(np.int64)

    if np.any(hit_indices < 0) or np.any(
        hit_indices >= len(scores)
    ):

        raise ValueError(
            "One or more hit indices are outside the scores array."
        )

    # --------------------------------------------------------
    # STEP 3: SORT AND REMOVE DUPLICATE INDICES
    # --------------------------------------------------------

    hit_indices = np.unique(hit_indices)

    hit_indices.sort()

    # --------------------------------------------------------
    # STEP 4: CALCULATE ENFORMER OUTPUT OFFSET
    # --------------------------------------------------------

    # Enformer input: 196608 bp
    # Enformer output: 896 bins x 128 bp = 114688 bp
    #
    # Enformer predicts the central portion of the input.
    # Therefore, the output begins 40960 bp into the input.

    prediction_length = len(scores) * bin_size

    if prediction_length > input_window_size:

        raise ValueError(
            "Prediction region cannot exceed input window size."
        )

    prediction_start_offset = (
        input_window_size - prediction_length
    ) // 2

    # Convert the input window's 1-based start coordinate
    # into a 0-based genomic coordinate.

    genomic_base = (
        window_start - 1 + prediction_start_offset
    )

    # --------------------------------------------------------
    # STEP 5: INITIALIZE FIRST REGION
    # --------------------------------------------------------

    first_index = hit_indices[0]

    current_start = (
        genomic_base + first_index * bin_size
    )

    current_end = current_start + bin_size

    current_max_score = float(scores[first_index])

    merged_regions = []

    # --------------------------------------------------------
    # STEP 6: MERGE NEARBY BINS
    # --------------------------------------------------------

    for index in hit_indices[1:]:

        next_start = (
            genomic_base + index * bin_size
        )

        next_end = next_start + bin_size

        next_score = float(scores[index])

        # Calculate gap between current region and next bin.

        gap = next_start - current_end

        if gap <= max_gap:

            # Merge next bin into current region.

            current_end = next_end

            # Keep maximum score in the merged region.

            current_max_score = max(
                current_max_score,
                next_score
            )

        else:

            # Save the current region if it meets
            # the minimum length requirement.

            region_length = current_end - current_start

            if region_length >= min_length:

                merged_regions.append(
                    (
                        current_start,
                        current_end,
                        current_max_score
                    )
                )

            # Start a new region.

            current_start = next_start
            current_end = next_end

            current_max_score = next_score

    # --------------------------------------------------------
    # STEP 7: SAVE THE LAST REGION
    # --------------------------------------------------------

    region_length = current_end - current_start

    if region_length >= min_length:

        merged_regions.append(
            (
                current_start,
                current_end,
                current_max_score
            )
        )

    # --------------------------------------------------------
    # STEP 8: DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== FUNCTION 7 OUTPUT ==========")

    print(
        "Original candidate bins:",
        len(hit_indices)
    )

    print(
        "Total merged enhancer regions:",
        len(merged_regions)
    )

    print(
        "Maximum merging gap:",
        max_gap,
        "bp"
    )

    print(
        "Minimum region length:",
        min_length,
        "bp"
    )

    print("\nMerged enhancer regions:")

    for number, (start, end, max_score) in enumerate(
        merged_regions, start=1
    ):

        print(
            f"Region {number}: "
            f"Start = {start}, "
            f"End = {end}, "
            f"Length = {end - start} bp, "
            f"Max score = {max_score:.6f}"
        )

    # --------------------------------------------------------
    # STEP 9: RETURN MERGED REGIONS
    # --------------------------------------------------------

    return merged_regions


# ============================================================
# APPLY FUNCTION 7
# ============================================================

merged_regions = merge_bins(
    hit_indices=hit_indices,
    scores=enhancer_scores,
    bin_size=128,
    max_gap=500,
    min_length=200,
    window_start=windows[0][1],
    input_window_size=196608
)


# ============================================================
# FUNCTION 8: EXPORT ENHANCER REGIONS TO BED
# ============================================================

def export_bed(
    enhancer_regions,
    chrom,
    output_path,
    score_scale=1000,
    score_mode="relative"
):
    """
    Export merged enhancer regions into a BED file.

    INPUT:
        enhancer_regions : Output from Function 7.
                           List of (start, end, max_score).

        chrom            : Chromosome name, e.g. "chr21".

        output_path      : Destination path for BED file.

        score_scale      : Maximum BED score (0-1000).
                           Default = 1000.

        score_mode       : "relative" or "probability".

            relative:
                Normalize scores across exported regions
                into the range 0-score_scale.

            probability:
                Multiply actual probabilities (0-1)
                by score_scale.

    OUTPUT:
        BED file with 6 columns:

        chrom
        chromStart
        chromEnd
        name
        score
        strand

    Coordinates:
        0-based, half-open.
    """

    from pathlib import Path
    import csv

    # --------------------------------------------------------
    # STEP 1: VALIDATE CHROMOSOME NAME
    # --------------------------------------------------------

    if not isinstance(chrom, str):

        raise TypeError(
            "Chromosome name must be a string."
        )

    chrom = chrom.strip()

    if not chrom or any(char.isspace() for char in chrom):

        raise ValueError(
            "Invalid chromosome name."
        )

    # --------------------------------------------------------
    # STEP 2: VALIDATE SCORE SETTINGS
    # --------------------------------------------------------

    if (
        isinstance(score_scale, bool)
        or not isinstance(score_scale, (int, np.integer))
        or not 0 <= score_scale <= 1000
    ):

        raise ValueError(
            "score_scale must be an integer between 0 and 1000."
        )

    if score_mode not in ("relative", "probability"):

        raise ValueError(
            "score_mode must be 'relative' or 'probability'."
        )

    # --------------------------------------------------------
    # STEP 3: VALIDATE OUTPUT PATH
    # --------------------------------------------------------

    output_file = Path(output_path).expanduser()

    if output_file.suffix.lower() != ".bed":

        raise ValueError(
            "Output file must have a .bed extension."
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # STEP 4: VALIDATE ENHANCER REGIONS
    # --------------------------------------------------------

    enhancer_regions = list(enhancer_regions)

    validated_regions = []

    for region in enhancer_regions:

        if len(region) != 3:

            raise ValueError(
                "Each region must contain "
                "(start, end, max_score)."
            )

        start, end, max_score = region

        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, np.integer))
            or not isinstance(end, (int, np.integer))
        ):

            raise ValueError(
                "Region coordinates must be integers."
            )

        start = int(start)
        end = int(end)

        if start < 0 or end <= start:

            raise ValueError(
                f"Invalid region coordinates: {start}, {end}"
            )

        if not np.isfinite(max_score):

            raise ValueError(
                "Region scores must be finite numbers."
            )

        validated_regions.append(
            (start, end, float(max_score))
        )

    # --------------------------------------------------------
    # STEP 5: SORT REGIONS BY GENOMIC POSITION
    # --------------------------------------------------------

    validated_regions.sort(
        key=lambda region: region[0]
    )

    # --------------------------------------------------------
    # STEP 6: EXTRACT RAW SCORES
    # --------------------------------------------------------

    raw_scores = np.array(
        [
            region[2]
            for region in validated_regions
        ],
        dtype=np.float64
    )

    # --------------------------------------------------------
    # STEP 7: CONVERT SCORES INTO BED SCORE RANGE
    # --------------------------------------------------------

    if score_mode == "probability":

        if np.any(raw_scores < 0) or np.any(raw_scores > 1):

            raise ValueError(
                "Probability scores must be between 0 and 1."
            )

        bed_scores = np.rint(
            raw_scores * score_scale
        ).astype(int)

    else:

        # Enformer signal scores are not probabilities.
        # Normalize the exported region scores relative
        # to the lowest and highest region scores.

        if len(raw_scores) == 0:

            bed_scores = np.array([], dtype=int)

        elif np.max(raw_scores) == np.min(raw_scores):

            # All regions have the same score.

            bed_scores = np.full(
                len(raw_scores),
                score_scale,
                dtype=int
            )

        else:

            normalized_scores = (
                (raw_scores - np.min(raw_scores))
                /
                (np.max(raw_scores) - np.min(raw_scores))
            )

            bed_scores = np.rint(
                normalized_scores * score_scale
            ).astype(int)

    # --------------------------------------------------------
    # STEP 8: WRITE BED FILE
    # --------------------------------------------------------

    with output_file.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(
            file,
            delimiter="\t",
            lineterminator="\n"
        )

        for index, (region, bed_score) in enumerate(
            zip(validated_regions, bed_scores)
        ):

            start, end, max_score = region

            enhancer_name = f"enhancer_{index}"

            # BED6 format:
            # chrom, start, end, name, score, strand

            writer.writerow(
                [
                    chrom,
                    start,
                    end,
                    enhancer_name,
                    int(bed_score),
                    "."
                ]
            )

    # --------------------------------------------------------
    # STEP 9: DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== FUNCTION 8 OUTPUT ==========")

    print(
        "Chromosome:",
        chrom
    )

    print(
        "Total enhancer regions:",
        len(validated_regions)
    )

    print(
        "Score mode:",
        score_mode
    )

    print(
        "Score scale:",
        score_scale
    )

    print(
        "BED file saved successfully!"
    )

    print(
        "File location:",
        output_file.resolve()
    )

    print("\nFirst 5 BED records:")

    with output_file.open(
        "r",
        encoding="utf-8"
    ) as file:

        for index, line in enumerate(file):

            if index == 5:
                break

            print(line.rstrip())

    return output_file


# ============================================================
# APPLY FUNCTION 8
# ============================================================

bed_file = export_bed(
    enhancer_regions=merged_regions,
    chrom="chr21",
    output_path=(
        r"C:\Users\KUBER\OneDrive\Desktop"
        r"\chr21_candidate_enhancers.bed"
    ),
    score_scale=1000,
    score_mode="relative"
)
