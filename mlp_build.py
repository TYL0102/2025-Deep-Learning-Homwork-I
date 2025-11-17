# ========================
# Deep Learning Homework I
# MLP Classification
# ========================

if __name__ == "__main__" : 
    print()

    # ===== I. Data Preprocessing =====
    print("===== I. Data Preprocessing =====")

    # define transformer + data augmentation (training dataset)
    from torchvision import transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),             # resize all image to 256x256
        transforms.RandomHorizontalFlip(p = 0.5),  # random horizontal flip (probability = 0.5)
        transforms.RandomVerticalFlip(p = 0.5),    # random vertical flip (probability = 0.5)
        transforms.ToTensor(),                     # convert image to tensor data
        transforms.Normalize(                      # convert tensor data to average = 0 and standard deviation = 1
            mean = [0.485, 0.456, 0.406],
            std = [0.229, 0.224, 0.225]
        )
    ])

    # define transformer (validation dataset)
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),             # resize all image to 256x256
        transforms.ToTensor(),                     # convert image to tensor data
        transforms.Normalize(                      # convert tensor data to average = 0 and standard deviation = 1
            mean = [0.485, 0.456, 0.406],
            std = [0.229, 0.224, 0.225]
        )
    ])

    # read from folder
    from torchvision.datasets import ImageFolder
    full_dataset = ImageFolder(root = "./chinastell_dataset", transform = train_transform)

    # split dataset to train dataset and val dataset (0.8 : 0.2)
    from torch.utils.data import random_split
    full_size = len(full_dataset)
    train_size = int(full_size * 0.8)
    val_size = full_size - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    val_dataset.dataset.transform = val_transform

    # build data loader
    from torch.utils.data import DataLoader
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True,  num_workers = 0, pin_memory = True)
    val_loader   = DataLoader(val_dataset,   batch_size = batch_size, shuffle = False, num_workers = 0, pin_memory = True)

    print(f"total image count: {len(full_dataset)}")
    print(f"classes: {full_dataset.classes}")
    print(f"train dataset: {len(train_dataset)}, val dataset: {len(val_dataset)}")
    print()

    # ===== Model Designing =====
    print("===== II. Model Designing =====")

    # activate GPU usage
    from torch import device, cuda
    target_device = device("cuda" if cuda.is_available() else "cpu")
    print(f"device using: {target_device}")

    # MLP model design
    from torch import nn
    class SteelMLP(nn.Module) : 
        def __init__(self, num_classes = 10) : 
            super().__init__()
            self.network = nn.Sequential(
                nn.Flatten(),

                nn.Linear(3 * 256 * 256, 512),
                nn.ReLU(),
                nn.Dropout(0.5),

                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.5),

                nn.Linear(128, num_classes),
            )
        def forward(self, input) : 
            return self.network(input)

    # build model
    model = SteelMLP(num_classes=10).to(target_device)
    print(f"build model complete, total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # ===== Loss Function / Optimizer Setting =====
    print("===== III. Loss Function / Optimizer Setting =====")

    # loss function
    criterion = nn.CrossEntropyLoss()
    print("loss function: CrossEntropyLoss")

    # optimizer
    from torch import optim
    optimizer = optim.SGD(model.parameters(), lr = 0.001)
    print("optimizer: SGD with learning rate 0.001")
    print()

    # ===== IV. Model Training =====
    print("===== IV. Model Training =====")

    from torch import no_grad
    epochs = 30
    train_losses = []
    train_accs   = []
    val_losses   = []
    val_accs     = []
    for epoch in range(epochs) : 
        # train
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader : 
            images = images.to(target_device)
            labels = labels.to(target_device)
            # predict and calculate loss
            predictions = model(images)
            loss = criterion(predictions, labels)
            # back propagation (update weights of the model)
            optimizer.zero_grad()  # clear gradient from previous round
            loss.backward()        # calculate adjustment of weights
            optimizer.step()       # update weights
            # update correct / total count
            epoch_loss += loss.item()
            _, predicted = predictions.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        # record loss and accuracy
        train_loss = epoch_loss / len(train_loader)
        train_losses.append(train_loss)
        train_acc  = 100. * correct / total
        train_accs.append(train_acc)
        # validate
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with no_grad() : 
            for images, labels in val_loader : 
                images = images.to(target_device)
                labels = labels.to(target_device)
                # predict and calculate loss
                predictions = model(images)
                loss = criterion(predictions, labels)
                # update correct / total count
                val_loss += loss.item()
                _, predicted = predictions.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        # record loss and accuracy
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)
        val_acc = 100. * correct / total
        val_accs.append(val_acc)
        # print
        print(f"[Epoch {epoch + 1:2d}/30] | "
            f"[Train] Loss: {train_loss:.4f} Acc: {train_acc:5.2f}% | "
            f"[Val] Loss: {val_loss:.4f} Acc: {val_acc:5.2f}%")
        
    # save model
    from torch import save
    best_epoch = val_accs.index(max(val_accs)) + 1
    best_val_acc = max(val_accs)
    save({
        "epoch" : best_epoch,
        "model_state_dict" : model.state_dict(),
        "optimizer_state_dict" : optimizer.state_dict(),
        "val_accuracy" : best_val_acc,
        "train_accs" : train_accs,
        "val_accs" : val_accs
    }, "best_mlp_model.pth")
    print(f"model with best accuracy {best_val_acc:.2f}% at epoch {best_epoch} saved as: best_mlp_model.pth")
    print()
    
    # ===== V. Model Evaluation =====
    print("===== V. Model Evaluation =====")

    # calculate accuracy, precision, recall, f1_score
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    model.eval()
    all_labels = []
    all_predictions = []
    with no_grad() : 
        for images, labels in val_loader : 
            images = images.to(target_device)
            labels = labels.to(target_device)
            all_labels.extend(labels.cpu().numpy())
            predictions = model(images)
            _, predicted = predictions.max(1)
            all_predictions.extend(predicted.cpu().numpy())
    y_true = np.array(all_labels)
    y_prediction = np.array(all_predictions)
    accuracy  = accuracy_score(y_true, y_prediction)
    precision = precision_score(y_true, y_prediction, average = "macro")
    recall    = recall_score(y_true, y_prediction, average = "macro")
    f1        = f1_score(y_true, y_prediction, average = "macro")
    print(f"Accuracy  : {accuracy * 100:5.2f}%")
    print(f"Precision : {precision * 100:5.2f}%")
    print(f"Recall    : {recall * 100:5.2f}%")
    print(f"F1-Score  : {f1 * 100:5.2f}%")

    import matplotlib.pyplot as plt
    plt.figure(figsize = (12, 5))
    # loss
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label = "Train Loss", color = "tab:blue")
    plt.plot(val_losses,   label = "Val Loss",   color = "tab:orange")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True)
    # accurcy
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label = "Train Acc", color = "tab:blue")
    plt.plot(val_accs,   label = "Val Acc",   color = "tab:orange")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training & Validation Accuracy")
    plt.legend()
    plt.grid(True)
    # save graph
    plt.tight_layout()
    plt.savefig("mlp_training_result.png", dpi = 300, bbox_inches = "tight")
    print("plt graph saved as: mlp_training_result.png")
    print()
    # show
    plt.show()