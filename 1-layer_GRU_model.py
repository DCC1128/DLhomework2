import re
import string
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np


def preprocess_text(text):
    """文本预处理"""
    text = text.lower()
    text = re.sub(r'<[^>]+>', '', text)  # 移除HTML标签
    text = text.translate(str.maketrans('', '', string.punctuation))  # 移除标点符号
    text = re.sub(r'\d+', '', text)  # 移除数字
    text = ' '.join(text.split())  # 移除多余空格
    return text


def build_vocab(texts):
    """构建词汇表"""
    word_freq = Counter()
    for text in texts:
        words = text.split()
        word_freq.update(words)

    word_to_idx = {'<PAD>': 0, '<UNK>': 1}
    for word, freq in word_freq.items():
        if freq >= 2:
            word_to_idx[word] = len(word_to_idx)

    return word_to_idx


def load_local_20newsgroups(root_dir, categories, subset):
    """读取本地20news数据"""
    subset_dir = os.path.join(root_dir, f"20news-bydate-{subset}")
    texts = []
    labels = []

    for category in categories:
        category_dir = os.path.join(subset_dir, category)
        if not os.path.exists(category_dir):
            raise FileNotFoundError(f"类别目录不存在: {category_dir}")

        for filename in os.listdir(category_dir):
            file_path = os.path.join(category_dir, filename)
            if os.path.isfile(file_path):
                with open(file_path, 'r', encoding='latin-1') as f:
                    texts.append(f.read())
                    labels.append(category)

    return texts, labels


def load_and_preprocess_data():
    """加载数据+拆分训练/验证/测试集"""
    categories = ['alt.atheism', 'soc.religion.christian']
    root_dir = r"20news_bydate"

    # 读取本地官方训练/测试集
    train_texts, train_labels = load_local_20newsgroups(root_dir, categories, subset='train')
    test_texts, test_labels = load_local_20newsgroups(root_dir, categories, subset='test')

    # 从官方训练集中拆分验证集（8:2，分层抽样）
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_texts, train_labels,
        test_size=0.2,
        random_state=42,
        stratify=train_labels
    )

    # 预处理文本
    X_train = [preprocess_text(doc) for doc in train_texts]
    X_val = [preprocess_text(doc) for doc in val_texts]
    X_test = [preprocess_text(doc) for doc in test_texts]

    # 编码标签
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_labels)
    y_val = label_encoder.transform(val_labels)
    y_test = label_encoder.transform(test_labels)

    # 构建词汇表
    word_to_idx = build_vocab(X_train + X_val + X_test)
    vocab_size = len(word_to_idx)

    print(f"词汇表大小: {vocab_size}")
    print(f"训练样本数量: {len(y_train)}")
    print(f"验证样本数量: {len(y_val)}")
    print(f"测试样本数量: {len(y_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test, word_to_idx, vocab_size


class NewsDataset(Dataset):
    """自定义数据集类：将文本转为tensor"""

    def __init__(self, texts, labels, word_to_idx, max_len=200):  # 关键：MAX_LEN从100→200
        self.texts = texts
        self.labels = labels
        self.word_to_idx = word_to_idx
        self.max_len = max_len

    def text_to_seq(self, text):
        """将文本转为索引序列，不足补0，超过截断"""
        words = text.split()
        seq = [self.word_to_idx.get(word, 1) for word in words]
        if len(seq) > self.max_len:
            seq = seq[:self.max_len]
        else:
            seq += [0] * (self.max_len - len(seq))
        return np.array(seq)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        seq = self.text_to_seq(self.texts[idx])
        label = self.labels[idx]
        return torch.tensor(seq, dtype=torch.long), torch.tensor(label, dtype=torch.long)



class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=200, hidden_dim=128, num_classes=2):  # 关键：embedding→200，hidden→128
        super(GRUClassifier, self).__init__()
        # 嵌入层：增大维度+初始化
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        nn.init.normal_(self.embedding.weight, mean=0, std=0.01)  # 嵌入层权重初始化

        # 1层GRU
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,  # 仍保持1层
            batch_first=True,
            bidirectional=False
        )
        # GRU权重初始化
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

        # 全连接层：增大容量+初始化
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()  # 激活函数

    def forward(self, x):
        # x: [batch_size, max_len]
        embed = self.embedding(x)  # [batch_size, 200, 200]
        output, h_n = self.gru(embed)
        h_n = h_n.squeeze(0)  # [batch_size, 128]
        h_n = self.dropout(h_n)

        # 新增中间层，提升拟合能力
        out = self.fc1(h_n)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)

        return logits


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs=15):  # epochs→15
    """训练模型"""
    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_seq, batch_label in train_loader:
            batch_seq = batch_seq.to(device)
            batch_label = batch_label.to(device)

            outputs = model(batch_seq)
            loss = criterion(outputs, batch_label)

            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

        # 学习率衰减
        scheduler.step()

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for batch_seq, batch_label in val_loader:
                batch_seq = batch_seq.to(device)
                batch_label = batch_label.to(device)

                outputs = model(batch_seq)
                loss = criterion(outputs, batch_label)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(batch_label.cpu().numpy())

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_targets, val_preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict()

        print(f"Epoch [{epoch + 1}/{epochs}] | 学习率: {scheduler.get_last_lr()[0]:.6f}")
        print(f"训练损失: {avg_train_loss:.4f} | 验证损失: {avg_val_loss:.4f} | 验证准确率: {val_acc:.4f}")

    model.load_state_dict(best_model_state)
    print(f"\n最优验证集准确率: {best_val_acc:.4f}")
    return model


def evaluate_model(model, test_loader, device):
    """在测试集上评估模型效果"""
    model.eval()
    test_preds = []
    test_targets = []
    with torch.no_grad():
        for batch_seq, batch_label in test_loader:
            batch_seq = batch_seq.to(device)
            batch_label = batch_label.to(device)

            outputs = model(batch_seq)
            preds = torch.argmax(outputs, dim=1)

            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(batch_label.cpu().numpy())

    test_acc = accuracy_score(test_targets, test_preds)
    conf_matrix = confusion_matrix(test_targets, test_preds)

    print("\n===== 测试集评估结果 =====")
    print(f"测试集准确率: {test_acc:.4f}")
    print("混淆矩阵:")
    print(conf_matrix)
    return test_acc


if __name__ == "__main__":
    # 步骤1：加载数据
    X_train, X_val, X_test, y_train, y_val, y_test, word_to_idx, vocab_size = load_and_preprocess_data()

    # 步骤2：优化超参数
    MAX_LEN = 200  # 100→200：保留更多文本信息
    EMBEDDING_DIM = 200  # 100→200：增强词嵌入表达
    HIDDEN_DIM = 128  # 64→128：增大GRU隐藏层容量
    BATCH_SIZE = 16  # 32→16：小批次训练更稳定
    LEARNING_RATE = 5e-4  # 1e-3→5e-4：更小学习率，收敛更平稳
    EPOCHS = 15  # 10→15：增加训练轮数
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 步骤3：创建数据集和数据加载器
    train_dataset = NewsDataset(X_train, y_train, word_to_idx, MAX_LEN)
    val_dataset = NewsDataset(X_val, y_val, word_to_idx, MAX_LEN)
    test_dataset = NewsDataset(X_test, y_test, word_to_idx, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 步骤4：初始化模型、损失、优化器、学习率调度器
    model = GRUClassifier(vocab_size, EMBEDDING_DIM, HIDDEN_DIM).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)  # 新增权重衰减，防止过拟合
    # 学习率衰减：每3轮学习率×0.8
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.8)

    # 步骤5：训练模型
    print("\n开始训练优化后的模型...")
    model = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, DEVICE, EPOCHS)

    # 步骤6：测试集评估
    test_acc = evaluate_model(model, test_loader, DEVICE)

    if test_acc < 0.7:
        print("\n⚠️ 测试集准确率仍未达0.7！")
    else:
        print("\n✅ 测试集准确率≥0.7，模型达标！")