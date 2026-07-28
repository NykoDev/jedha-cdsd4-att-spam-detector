import os
import requests
import tarfile
import mlflow
import torch
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.metrics import f1_score, precision_score, recall_score
load_dotenv()

def load_and_extract_compressed_files(url,output_path,extract_dir):
    """
    Load a compressed file from a URL and extract it to a directory.
    
    Args:
        url (str): The URL of the compressed file.
        output_path (str): The path where the compressed file will be saved.
        extract_dir (str): The directory where the compressed file will be extracted.
    """
    # Download the dataset
    if not os.path.exists(output_path):
        response = requests.get(url, stream=True)
        with open(output_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    file.write(chunk)
        print("Download complete.")
    if not os.path.exists(extract_dir):
        # Extract all contents to a specific folder
        with tarfile.open(output_path, "r:gz") as tar:
            tar.extractall(path=extract_dir)  # Replace with your target folder

        print("Extraction complete!")


def pad_documents(documents, max_length=300):
    """
    Truncate and pad documents with 0 to a maximum length.
    
    Args:
        documents (list): List of documents.
        max_length (int): Maximum length of documents.
    
    Returns:
        list: List of padded documents.
    """
    return [doc[:max_length] + [0] * (max_length - len(doc)) for doc in documents]

def text_preprocessing(text):
    """
    Preprocess text data.
    - text to lower case
    - remove special characters
    - remove extra spaces
    
    Args:
        text (str): Text to preprocess.
    
    Returns:
        str: Preprocessed text.
    """
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)      # supprime HTML
    text = re.sub(r'[^a-z0-9\s]', '', text) # supprime ponctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train_nn_model(model, train_loader, val_loader, criterion, optimizer,
          epochs=100, patience=3, verbose=True, experiment_name="nn_model",
          extra_params=None):

    """
    Train a neural network model with MLflow tracking.

    Args:
        model: The neural network model to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        criterion: Loss function.
        optimizer: Optimizer for training.
        epochs: Number of epochs to train.
        patience: Number of epochs to wait for improvement.
        verbose: Whether to print progress.
        experiment_name: Name of the MLflow experiment.
        extra_params (dict, optional): Additional params to log to MLflow,
            specific to the model being trained (e.g. use of a WeightedRandomSampler,
            embedding_dim, pooling_type...).

        Returns:
            dict: Training history.
    """

    history = {'loss': [], 'val_loss': [], 'f1': [], 'val_f1': []}
    best_val_loss = float('inf')
    patience_counter = 0
    best_weights = None

    # GPU memory
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # MLFLOW configuration
    mlflow_tracking_uri = os.getenv('MLFLOW_TRACKING_URI')
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run():

        params = {
            "epochs": epochs,
            "patience": patience,
            "optimizer": type(optimizer).__name__,
            "lr": optimizer.param_groups[0]['lr'],
            "batch_size": train_loader.batch_size,
        }
        if extra_params:
            params.update(extra_params)

        mlflow.log_params(params)

        for epoch in range(epochs):
            # mode training
            model.train()
            total_loss = 0
            train_preds, train_labels = [], []

            pbar = tqdm(train_loader,
                        desc=f"Epoch {epoch+1}/{epochs}",
                        disable=not verbose)

            for inputs, labels in pbar:
                # move data to device
                inputs, labels = inputs.to(device), labels.to(device)
                # forward pass
                optimizer.zero_grad()
                outputs = model(inputs).squeeze()
                loss = criterion(outputs, labels)
                # backward propagation
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                train_preds.extend((outputs > 0.5).float().tolist())
                train_labels.extend(labels.tolist())
                # pbar.set_postfix({'batch_loss': f'{loss.item():.4f}'})

            train_loss_avg = total_loss / len(train_loader)
            train_f1 = f1_score(train_labels, train_preds, zero_division=0)
            train_precision = precision_score(train_labels, train_preds, zero_division=0)
            train_recall = recall_score(train_labels, train_preds, zero_division=0)

            # Validation
            model.eval()
            val_total_loss = 0
            val_preds, val_labels = [], []
            with torch.no_grad():
                for inputs, labels in val_loader:
                    # move data to device
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs).squeeze()
                    loss = criterion(outputs, labels)
                    val_total_loss += loss.item()
                    val_preds.extend((outputs > 0.5).float().tolist())
                    val_labels.extend(labels.tolist())

            val_loss_avg = val_total_loss / len(val_loader)
            val_f1 = f1_score(val_labels, val_preds, zero_division=0)
            val_precision = precision_score(val_labels, val_preds, zero_division=0)
            val_recall = recall_score(val_labels, val_preds, zero_division=0)

            history['loss'].append(train_loss_avg)
            history['val_loss'].append(val_loss_avg)
            history['f1'].append(train_f1)
            history['val_f1'].append(val_f1)

            mlflow.log_metrics({
                "train_loss": train_loss_avg,
                "val_loss": val_loss_avg,
                "train_f1": train_f1,
                "val_f1": val_f1,
                "train_precision": train_precision,
                "val_precision": val_precision,
                "train_recall": train_recall,
                "val_recall": val_recall,
            }, step=epoch)

            if verbose:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Loss: {train_loss_avg:.4f} | "
                      f"Val Loss: {val_loss_avg:.4f}, Val F1: {val_f1:.4f}")

            # Early stopping
            if val_loss_avg < best_val_loss:
                best_val_loss = val_loss_avg
                patience_counter = 0
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if verbose:
                    print(f"  ↳ No improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch+1}. "
                              f"Best val_loss: {best_val_loss:.4f}")
                    model.load_state_dict(best_weights)
                    mlflow.log_param("stopped_at_epoch", epoch + 1 - patience)
                    break

        mlflow.log_metrics({
            "best_val_loss": best_val_loss,
            "best_val_f1": max(history['val_f1']),
        })

    return history

def predict_nn_model(model, dataloader):
    """
    Fait des prédictions sur un dataloader donné.
    
    Args:
        model: Le modèle entraîné.
        dataloader: Le dataloader à utiliser pour les prédictions.
        
    Returns:
        tuple: (all_preds, all_labels, good_preds_rate)
            - all_preds: Liste des prédictions.
            - all_labels: Liste des vraies étiquettes.
            - good_preds_rate: Taux de bonnes prédictions.
    """
    device = next(model.parameters()).device  # récupère le device du modèle
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs).squeeze()
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    
    good_preds_rate = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    return all_preds, all_labels, good_preds_rate