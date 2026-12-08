
import torch


# ============================================================
# CONFIGURATION
# ============================================================

NOISE_STD = 0.01
MAX_SHIFT = 2
PRIMARY_FEATURE = 0


# ============================================================
# PRIMARY SENSOR JITTER
# ============================================================

def add_sensor_jitter(
    x,
    noise_std=NOISE_STD,
    feature_index=PRIMARY_FEATURE
):
    """
    Add small Gaussian noise to the primary sensor.

    Other features remain unchanged, including
    binary control/status signals.
    """

    augmented = x.clone()

    noise = torch.randn_like(
        augmented[:, :, feature_index]
    ) * noise_std

    augmented[:, :, feature_index] += noise

    return augmented


# ============================================================
# TEMPORAL SHIFT
# ============================================================

def temporal_shift(x, max_shift=MAX_SHIFT):
    """
    Shift each sequence slightly in time.

    Boundary values are repeated rather than
    introducing zero-padding or circular wrapping.

    Shape remains [B, T, F].
    """

    if max_shift < 0:
        raise ValueError("max_shift must be nonnegative")

    batch_size, seq_len, features = x.shape

    augmented = x.clone()

    effective_max_shift = min(
        max_shift,
        seq_len - 1
    )

    for i in range(batch_size):

        shift = int(
            torch.randint(
                -effective_max_shift,
                effective_max_shift + 1,
                (1,),
                device=x.device
            ).item()
        )

        if shift > 0:
            augmented[i, shift:] = x[i, :-shift]
            augmented[i, :shift] = x[i, 0:1]

        elif shift < 0:
            k = -shift
            augmented[i, :-k] = x[i, k:]
            augmented[i, -k:] = x[i, -1:]

    return augmented


# ============================================================
# GENERATE TWO CONTRASTIVE VIEWS
# ============================================================

def create_contrastive_views(x):
    """
    Create two independently augmented versions
    of the same batch of telemetry windows.

    Input:
        [B, T, F]

    Output:
        view1: [B, T, F]
        view2: [B, T, F]
    """

    view1 = temporal_shift(x)
    view1 = add_sensor_jitter(view1)

    view2 = temporal_shift(x)
    view2 = add_sensor_jitter(view2)

    return view1, view2


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    torch.manual_seed(42)

    x = torch.randn(
        32,
        100,
        25,
        device=device
    )

    view1, view2 = create_contrastive_views(x)

    print("\n===== CONTRASTIVE AUGMENTATION TEST =====")
    print("Device:", device)
    print("Original shape:", x.shape)
    print("View 1 shape:", view1.shape)
    print("View 2 shape:", view2.shape)

    assert view1.shape == x.shape
    assert view2.shape == x.shape

    assert torch.isfinite(view1).all()
    assert torch.isfinite(view2).all()

    assert not torch.equal(view1, x)
    assert not torch.equal(view2, x)

    print("Contrastive augmentation test PASSED!")
