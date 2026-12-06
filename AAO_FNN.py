"""Train and run the AAO color-filter forward surrogate."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


GEOMETRY = ("r_nm", "p_nm", "topAg_nm", "AAO_nm", "botAg_nm")
LAB = ("L", "a", "b")
WAVELENGTHS = np.arange(400, 701)
SPECTRUM = tuple(f"T_{nm}" for nm in WAVELENGTHS)
TARGETS = {"spectrum": SPECTRUM, "lab": LAB}
PROFILES = {
    "baseline": ((64, 128, 128, 128), "relu", 2000, 16, 1e-3),
    "midas": ((512, 512, 256, 512, 512, 256), "leaky_relu", 1700, 32, 3.613e-4),
}


def build_model(output_dim, hidden_sizes=PROFILES["baseline"][0], activation="relu"):
    activation_layer = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}[activation]
    layers = []
    width = len(GEOMETRY)
    for hidden_width in hidden_sizes:
        layers.extend([nn.Linear(width, hidden_width), activation_layer()])
        width = hidden_width
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


def read_table(path):
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Use a .csv or .xlsx input file.")


def values(frame, columns):
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing {len(missing)} required column(s): {', '.join(missing[:6])}")
    array = frame.loc[:, list(columns)].to_numpy(dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("The required columns must contain finite numeric values and at least one row.")
    return array


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


@torch.inference_mode()
def infer(model, inputs, batch_size, device):
    model.eval()
    return torch.cat([model(batch.to(device)).cpu() for batch in tensor(inputs).split(batch_size)]).numpy()


def train(args, device):
    columns = TARGETS[args.target]
    frame = read_table(args.data)
    geometry, target = values(frame, GEOMETRY), values(frame, columns)
    if len(frame) < 3:
        raise ValueError("Training requires at least three rows for the train, validation and test splits.")

    torch.manual_seed(args.seed)
    order = np.random.default_rng(args.seed).permutation(len(frame))
    heldout_size = max(1, int(0.15 * len(order)))
    validation, test, training = np.split(order, [heldout_size, 2 * heldout_size])
    x_scaler = StandardScaler().fit(geometry[training])
    y_scaler = StandardScaler().fit(target[training])
    x_norm = x_scaler.transform(geometry)
    y_norm = y_scaler.transform(target)
    batches = DataLoader(
        TensorDataset(tensor(x_norm[training]), tensor(y_norm[training])),
        batch_size=args.batch_size,
        shuffle=True,
    )

    hidden_sizes, activation, *_ = PROFILES[args.profile]
    model = build_model(len(columns), hidden_sizes, activation).to(device)
    for layer in model:
        if isinstance(layer, nn.Linear):
            slope = 0.01 if activation == "leaky_relu" else 0
            nn.init.kaiming_uniform_(layer.weight, a=slope, nonlinearity=activation)
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        squared_error = 0.0
        for x_batch, y_batch in batches:
            optimizer.zero_grad()
            loss = criterion(model(x_batch.to(device)), y_batch.to(device))
            loss.backward()
            optimizer.step()
            squared_error += loss.item() * len(x_batch)
        train_rmse = np.sqrt(squared_error / len(training))
        val_prediction = infer(model, x_norm[validation], args.batch_size, device)
        val_rmse = np.sqrt(np.mean((val_prediction - y_norm[validation]) ** 2))
        if not np.isfinite([train_rmse, val_rmse]).all():
            raise ValueError(f"Training produced a non-finite loss at epoch {epoch}.")
        history.append((epoch, train_rmse, val_rmse))
        if epoch == 1 or epoch % 100 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:4d} | train RMSE {train_rmse:.6f} | validation RMSE {val_rmse:.6f}")

    actual = target[test]
    predicted = y_scaler.inverse_transform(infer(model, x_norm[test], args.batch_size, device))
    test_rmse = np.sqrt(np.mean((predicted - actual) ** 2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": "aao-fnn-v1",
        "geometry_columns": list(GEOMETRY),
        "target": args.target,
        "hidden_sizes": list(hidden_sizes),
        "activation": activation,
        "target_columns": list(columns),
        "model_state": {key: weight.cpu() for key, weight in model.state_dict().items()},
        "input_mean": torch.from_numpy(x_scaler.mean_),
        "input_scale": torch.from_numpy(x_scaler.scale_),
        "output_mean": torch.from_numpy(y_scaler.mean_),
        "output_scale": torch.from_numpy(y_scaler.scale_),
    }
    torch.save(checkpoint, args.output_dir / f"fnn_{args.target}.pt")
    metrics = pd.DataFrame(history, columns=["Epoch", "Train_RMSE", "Val_RMSE"])
    metrics.to_excel(args.output_dir / "1_rmse_vs_epoch.xlsx", index=False, engine="openpyxl")
    save_results(args.output_dir, metrics, actual, predicted, args.target)
    print(f"Held-out RMSE in original target units: {test_rmse:.6f}")
    print(f"Results saved to {args.output_dir}")


def save_results(directory, metrics, actual, predicted, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(metrics["Epoch"], metrics["Train_RMSE"], label="Training")
    ax.plot(metrics["Epoch"], metrics["Val_RMSE"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Standardized RMSE", title="Training and validation")
    ax.legend()
    fig.savefig(directory / "rmse_curve.png", dpi=150)
    plt.close(fig)

    if target == "lab":
        table = pd.DataFrame(np.column_stack([actual, predicted]),
                             columns=[f"{kind}_{c}" for kind in ("Actual", "Predicted") for c in LAB])
        table.to_csv(directory / "lab_predictions.csv", index=False)
        return

    sample_names = [f"Sample_{i}" for i in range(1, len(actual) + 1)]
    with pd.ExcelWriter(directory / "2_spectrum_prediction_results.xlsx", engine="openpyxl") as writer:
        for label, spectra in (("Actual", actual), ("Predicted", predicted)):
            table = pd.DataFrame(spectra.T, columns=sample_names)
            table.insert(0, "Wavelength", WAVELENGTHS)
            table.to_excel(writer, sheet_name=label, index=False)

    scatter_columns = ["Actual_Transmittance", "Predicted_Transmittance"]
    scatter = pd.DataFrame(dict(zip(scatter_columns, [actual.ravel(), predicted.ravel()])))
    if len(scatter) < 1_048_576:
        scatter.to_excel(directory / "3_scatter_actual_vs_predicted.xlsx", index=False, engine="openpyxl")
    else:
        scatter.to_csv(directory / "3_scatter_actual_vs_predicted.csv", index=False)

    count = min(3, len(actual))
    fig, axes = plt.subplots(count, 1, figsize=(8, 2.7 * count), layout="constrained", squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        ax.plot(WAVELENGTHS, actual[i], label="Actual")
        ax.plot(WAVELENGTHS, predicted[i], "--", label="Predicted")
        ax.set(title=sample_names[i], ylabel="Transmittance")
        ax.legend()
    axes[-1, 0].set_xlabel("Wavelength (nm)")
    fig.savefig(directory / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    ax.scatter(actual, predicted, alpha=0.25, s=6)
    bounds = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(bounds, bounds, "k--", label="Ideal")
    ax.set(xlabel="Actual transmittance", ylabel="Predicted transmittance", aspect="equal")
    ax.legend()
    fig.savefig(directory / "scatter_all.png", dpi=150)
    plt.close(fig)


def predict(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=not args.trust_legacy_checkpoint)
    geometry = values(read_table(args.data), GEOMETRY)
    if checkpoint.get("format") == "aao-fnn-v1":
        columns = TARGETS[checkpoint["target"]]
        if checkpoint["geometry_columns"] != list(GEOMETRY) or checkpoint["target_columns"] != list(columns):
            raise ValueError("The checkpoint columns do not match the supported geometry or target schema.")
        inputs = (geometry - checkpoint["input_mean"].numpy()) / checkpoint["input_scale"].numpy()
        output_scale, output_mean = checkpoint["output_scale"].numpy(), checkpoint["output_mean"].numpy()
    elif args.trust_legacy_checkpoint and {"model_state", "scaler_X", "scaler_Y"} <= checkpoint.keys():
        scaler_x, scaler_y = checkpoint["scaler_X"], checkpoint["scaler_Y"]
        try:
            columns = {3: LAB, 301: SPECTRUM}[len(scaler_y.mean_)]
        except KeyError as exc:
            raise ValueError("The legacy checkpoint must predict three Lab values or 301 wavelengths.") from exc
        inputs = scaler_x.transform(geometry)
        output_scale, output_mean = scaler_y.scale_, scaler_y.mean_
    else:
        raise ValueError("Expected an AAO FNN checkpoint.")

    model = build_model(
        len(columns),
        checkpoint.get("hidden_sizes", PROFILES["baseline"][0]),
        checkpoint.get("activation", "relu"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    predicted = infer(model, inputs, args.batch_size, device) * output_scale + output_mean
    result = pd.DataFrame(geometry, columns=GEOMETRY).join(pd.DataFrame(predicted, columns=columns))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".xlsx":
        result.to_excel(args.output, index=False, engine="openpyxl")
    else:
        result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and evaluate a forward model")
    train_parser.add_argument("--target", choices=TARGETS, default="spectrum")
    train_parser.add_argument("--profile", choices=PROFILES, default="baseline")
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--learning-rate", type=float)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--output-dir", type=Path, default=Path("outputs/fnn"))

    predict_parser = commands.add_parser("predict", help="Predict from a geometry table")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.add_argument("--trust-legacy-checkpoint", action="store_true",
                                help="Allow loading a legacy pickle checkpoint from a trusted source")

    for command in (train_parser, predict_parser):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--batch-size", type=int)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    args = parser.parse_args()
    if args.command == "train":
        _, _, epochs, batch_size, learning_rate = PROFILES[args.profile]
        args.epochs = epochs if args.epochs is None else args.epochs
        args.batch_size = batch_size if args.batch_size is None else args.batch_size
        args.learning_rate = learning_rate if args.learning_rate is None else args.learning_rate
    elif args.batch_size is None:
        args.batch_size = 256
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "train" and (args.epochs < 1 or not 0 < args.learning_rate < float("inf")):
        parser.error("--epochs and --learning-rate must be positive and finite")
    if args.command == "predict" and args.output.suffix.lower() not in {".csv", ".xlsx"}:
        parser.error("--output must end in .csv or .xlsx")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or auto.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    try:
        {"train": train, "predict": predict}[args.command](args, device)
    except (OSError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
