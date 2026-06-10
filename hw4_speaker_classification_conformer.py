# %% [markdown]
# 【 History 】
# Baseline: Private Score 0.66475 / Best Score 0.66475 V10
# 1、第一次优化：启用多层 Encoder（num_layers=2），
#     结果：Private Score 0.74225 / Best Score 0.74225 V11
# 2、第二次优化：nhead 2 -> 4, dim_feedforward = 256 -> 512,增加activetion = "gelu"，warmup_step 1000 -> 1500,total_steps 70000-> 80000
#     结果：Private Score 0.78525 / Best Score 0.78525 V12
# 3、把Transformer换成Conformer
#     结果：提升有限（基线 V12 已 0.785）
# 4、Conformer + lengths mask + masked pool + ffn_expansion=6 + 推理中心裁128
#     结果：~0.63（推理裁切导致，非模型必然失败）
# 5、推理恢复：整段 mel + pad + lengths + mask（与 V12 信息量对齐）
#     结果：0.82275
# 6、Boss：SAP（Self-Attention Pooling）+ AM-Softmax
#     结果：待跑

# %% [markdown] {"id":"C_jdZ5vHJ4A9","jupyter":{"outputs_hidden":false}}
# # Task description
# - Classify the speakers of given features.
# - Main goal: Learn how to use transformer.
# - Baselines:
#   - Easy: Run sample code and know how to use transformer.
#   - Medium: Know how to adjust parameters of transformer.
#   - Strong: Construct [conformer](https://arxiv.org/abs/2005.08100) which is a variety of transformer. 
#   - Boss: Implement [Self-Attention Pooling](https://arxiv.org/pdf/2008.01077v1.pdf) & [Additive Margin Softmax](https://arxiv.org/pdf/1801.05599.pdf) to further boost the performance.
# 
# - Other links
#   - Competiton: [link](https://www.kaggle.com/t/49ea0c385a974db5919ec67299ba2e6b)
#   - Slide: [link](https://docs.google.com/presentation/d/1LDAW0GGrC9B6D7dlNdYzQL6D60-iKgFr/edit?usp=sharing&ouid=104280564485377739218&rtpof=true&sd=true)
#   - Data: [link](https://github.com/googly-mingto/ML2023HW4/releases)
# 
# # Download dataset
# - Data is [here](https://drive.google.com/drive/folders/1vI1kuLB-q1VilIftiwnPOCAeOOFfBZge?usp=sharing)

# %% [code] {"id":"gtKxUzSgXKj3","outputId":"b5c1719f-4e86-44ca-83d4-76cc14d96062","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:52:34.940189Z","iopub.execute_input":"2026-05-29T01:52:34.940479Z","iopub.status.idle":"2026-05-29T01:55:26.699848Z","shell.execute_reply.started":"2026-05-29T01:52:34.940456Z","shell.execute_reply":"2026-05-29T01:55:26.699031Z"}}
!wget https://github.com/googly-mingto/ML2023HW4/releases/download/data/Dataset.tar.gz.partaa
!wget https://github.com/googly-mingto/ML2023HW4/releases/download/data/Dataset.tar.gz.partab
!wget https://github.com/googly-mingto/ML2023HW4/releases/download/data/Dataset.tar.gz.partac
!wget https://github.com/googly-mingto/ML2023HW4/releases/download/data/Dataset.tar.gz.partad

!cat Dataset.tar.gz.part* > Dataset.tar.gz
!rm Dataset.tar.gz.partaa
!rm Dataset.tar.gz.partab
!rm Dataset.tar.gz.partac
!rm Dataset.tar.gz.partad
# unzip the file
!tar zxf Dataset.tar.gz
!rm Dataset.tar.gz

# %% [code] {"id":"U6Y1cfpDfpON","outputId":"4f562818-1b49-4fd3-8a98-ba6d3cd3d4f2","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:26.701659Z","iopub.execute_input":"2026-05-29T01:55:26.701903Z","iopub.status.idle":"2026-05-29T01:55:26.823741Z","shell.execute_reply.started":"2026-05-29T01:55:26.701876Z","shell.execute_reply":"2026-05-29T01:55:26.822355Z"}}
!tar zxf Dataset.tar.gz

# %% [code] {"id":"E6burzCXIyuA","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:26.825323Z","iopub.execute_input":"2026-05-29T01:55:26.825648Z","iopub.status.idle":"2026-05-29T01:55:30.981781Z","shell.execute_reply.started":"2026-05-29T01:55:26.825610Z","shell.execute_reply":"2026-05-29T01:55:30.981301Z"}}
import numpy as np
import torch
import random

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

set_seed(87)

# %% [markdown] {"id":"k7dVbxW2LASN","jupyter":{"outputs_hidden":false}}
# # Data
# 
# ## Dataset
# - Original dataset is [Voxceleb2](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html).
# - The [license](https://creativecommons.org/licenses/by/4.0/) and [complete version](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/files/license.txt) of Voxceleb2.
# - We randomly select 600 speakers from Voxceleb2.
# - Then preprocess the raw waveforms into mel-spectrograms.
# 
# - Args:
#   - data_dir: The path to the data directory.
#   - metadata_path: The path to the metadata.
#   - segment_len: The length of audio segment for training. 
# - The architecture of data directory \\
#   - data directory \\
#   |---- metadata.json \\
#   |---- testdata.json \\
#   |---- mapping.json \\
#   |---- uttr-{random string}.pt \\
# 
# - The information in metadata
#   - "n_mels": The dimention of mel-spectrogram.
#   - "speakers": A dictionary. 
#     - Key: speaker ids.
#     - value: "feature_path" and "mel_len"
# 
# 
# For efficiency, we segment the mel-spectrograms into segments in the traing step.

# %% [code] {"id":"KpuGxl4CI2pr","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:30.982874Z","iopub.execute_input":"2026-05-29T01:55:30.983303Z","iopub.status.idle":"2026-05-29T01:55:30.991721Z","shell.execute_reply.started":"2026-05-29T01:55:30.983279Z","shell.execute_reply":"2026-05-29T01:55:30.990954Z"}}
import os
import json
import torch
import random
from pathlib import Path
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
 
 
class myDataset(Dataset):
	def __init__(self, data_dir, segment_len=128):
		self.data_dir = data_dir #数据文件地址
		self.segment_len = segment_len #数据的地址
	
		# Load the mapping from speaker neme to their corresponding id. 
		mapping_path = Path(data_dir) / "mapping.json"
		mapping = json.load(mapping_path.open())
		self.speaker2id = mapping["speaker2id"]
	
		# Load metadata of training data.
		metadata_path = Path(data_dir) / "metadata.json"
		metadata = json.load(open(metadata_path))["speakers"]
	
		# Get the total number of speaker.
		self.speaker_num = len(metadata.keys())
		self.data = []
		for speaker in metadata.keys():
			for utterances in metadata[speaker]:
				self.data.append([utterances["feature_path"], self.speaker2id[speaker]])
 
	def __len__(self):
			return len(self.data)
 
	def __getitem__(self, index):
		feat_path, speaker = self.data[index]
		# Load preprocessed mel-spectrogram.
		mel = torch.load(os.path.join(self.data_dir, feat_path))

		# Segmemt mel-spectrogram into "segment_len" frames.
		if len(mel) > self.segment_len:
			# Randomly get the starting point of the segment.
			start = random.randint(0, len(mel) - self.segment_len)
			# Get a segment with "segment_len" frames.
			mel = torch.FloatTensor(mel[start:start+self.segment_len])
		else:
			mel = torch.FloatTensor(mel)
		# Turn the speaker id into long for computing loss later.
		speaker = torch.FloatTensor([speaker]).long()
		return mel, speaker
 
	def get_speaker_number(self):
		return self.speaker_num

# %% [markdown] {"id":"668hverTMlGN","jupyter":{"outputs_hidden":false}}
# ## Dataloader
# - Split dataset into training dataset(90%) and validation dataset(10%).
# - Create dataloader to iterate the data.

# %% [code] {"id":"B7c2gZYoJDRS","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:30.993719Z","iopub.execute_input":"2026-05-29T01:55:30.994499Z","iopub.status.idle":"2026-05-29T01:55:31.007338Z","shell.execute_reply.started":"2026-05-29T01:55:30.994462Z","shell.execute_reply":"2026-05-29T01:55:31.006420Z"}}
import torch
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence


def collate_batch(batch):
	# Process features within a batch.
	"""Collate a batch of data."""
	mel, speaker = zip(*batch)
	lengths = torch.tensor([m.shape[0] for m in mel], dtype=torch.long)
	mel = pad_sequence(list(mel), batch_first=True, padding_value=-20)
	labels = torch.tensor(speaker, dtype=torch.long)
	return mel, labels, lengths


def get_dataloader(data_dir, batch_size, n_workers, segment_len=128, split_seed=87):
	"""Generate dataloader"""
	dataset = myDataset(data_dir, segment_len=segment_len)
	speaker_num = dataset.get_speaker_number()
	trainlen = int(0.9 * len(dataset))
	lengths = [trainlen, len(dataset) - trainlen]
	split_gen = torch.Generator().manual_seed(split_seed)
	trainset, validset = random_split(dataset, lengths, generator=split_gen)

	train_loader = DataLoader(
		trainset,
		batch_size=batch_size,
		shuffle=True,
		drop_last=True,
		num_workers=n_workers,
		pin_memory=True,
		collate_fn=collate_batch,
	)
	valid_loader = DataLoader(
		validset,
		batch_size=batch_size,
		num_workers=n_workers,
		drop_last=True,
		pin_memory=True,
		collate_fn=collate_batch,
	)

	return train_loader, valid_loader, speaker_num

# %% [markdown] {"id":"5FOSZYxrMqhc","jupyter":{"outputs_hidden":false}}
# # Model
# - TransformerEncoderLayer:
#   - Base transformer encoder layer in [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
#   - Parameters:
#     - d_model: the number of expected features of the input (required).
# 
#     - nhead: the number of heads of the multiheadattention models (required).
# 
#     - dim_feedforward: the dimension of the feedforward network model (default=2048).
# 
#     - dropout: the dropout value (default=0.1).
# 
#     - activation: the activation function of intermediate layer, relu or gelu (default=relu).
# 
# - TransformerEncoder:
#   - TransformerEncoder is a stack of N transformer encoder layers
#   - Parameters:
#     - encoder_layer: an instance of the TransformerEncoderLayer() class (required).
# 
#     - num_layers: the number of sub-encoder-layers in the encoder (required).
# 
#     - norm: the layer normalization component (optional).

# %% [code] {"id":"iXZ5B0EKJGs8","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:31.008318Z","iopub.execute_input":"2026-05-29T01:55:31.008593Z","iopub.status.idle":"2026-05-29T01:55:31.020747Z","shell.execute_reply.started":"2026-05-29T01:55:31.008570Z","shell.execute_reply":"2026-05-29T01:55:31.020037Z"}}
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Conformer (Strong): https://arxiv.org/abs/2005.08100
# Boss: SAP pooling + AM-Softmax (https://arxiv.org/pdf/2008.01077v1.pdf,
#       https://arxiv.org/pdf/1801.05599.pdf)
# ---------------------------------------------------------------------------

def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
	"""True = padding position (to ignore in attention / pooling)."""
	device = lengths.device
	return torch.arange(max_len, device=device).unsqueeze(0) >= lengths.unsqueeze(1)


class FeedForwardModule(nn.Module):
	"""Conformer FFN: LayerNorm -> Linear -> SiLU -> Linear."""

	def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
		super().__init__()
		d_ff = d_model * expansion_factor
		self.net = nn.Sequential(
			nn.LayerNorm(d_model),
			nn.Linear(d_model, d_ff),
			nn.SiLU(),
			nn.Dropout(dropout),
			nn.Linear(d_ff, d_model),
			nn.Dropout(dropout),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


class ConvolutionModule(nn.Module):
	"""Local temporal modeling: pointwise -> GLU -> depthwise conv -> BN -> SiLU."""

	def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
		super().__init__()
		if kernel_size % 2 != 1:
			raise ValueError("conv_kernel_size must be odd")
		padding = (kernel_size - 1) // 2
		self.layer_norm = nn.LayerNorm(d_model)
		self.sequential = nn.Sequential(
			nn.Conv1d(d_model, 2 * d_model, kernel_size=1),
			nn.GLU(dim=1),
			nn.Conv1d(
				d_model,
				d_model,
				kernel_size,
				padding=padding,
				groups=d_model,
			),
			nn.BatchNorm1d(d_model),
			nn.SiLU(),
			nn.Conv1d(d_model, d_model, kernel_size=1),
			nn.Dropout(dropout),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (B, T, D)
		x = self.layer_norm(x)
		x = x.transpose(1, 2)  # (B, D, T)
		x = self.sequential(x)
		return x.transpose(1, 2)


class ConformerBlock(nn.Module):
	def __init__(
		self,
		d_model: int = 80,
		n_heads: int = 4,
		ffn_expansion: int = 4,
		conv_kernel_size: int = 31,
		dropout: float = 0.1,
	):
		super().__init__()
		self.ffn1 = FeedForwardModule(d_model, ffn_expansion, dropout)
		self.mhsa = nn.MultiheadAttention(
			d_model, n_heads, dropout=dropout, batch_first=True
		)
		self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
		self.ffn2 = FeedForwardModule(d_model, ffn_expansion, dropout)
		self.final_norm = nn.LayerNorm(d_model)

	def forward(
		self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
	) -> torch.Tensor:
		x = x + 0.5 * self.ffn1(x)
		attn_out, _ = self.mhsa(
			x, x, x, key_padding_mask=key_padding_mask, need_weights=False
		)
		x = x + attn_out
		x = x + self.conv(x)
		x = x + 0.5 * self.ffn2(x)
		return self.final_norm(x)


class ConformerEncoder(nn.Module):
	def __init__(
		self,
		num_layers: int = 2,
		d_model: int = 80,
		n_heads: int = 4,
		ffn_expansion: int = 4,
		conv_kernel_size: int = 31,
		dropout: float = 0.1,
	):
		super().__init__()
		self.layers = nn.ModuleList(
			[
				ConformerBlock(
					d_model=d_model,
					n_heads=n_heads,
					ffn_expansion=ffn_expansion,
					conv_kernel_size=conv_kernel_size,
					dropout=dropout,
				)
				for _ in range(num_layers)
			]
		)

	def forward(
		self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
	) -> torch.Tensor:
		for layer in self.layers:
			x = layer(x, key_padding_mask=key_padding_mask)
		return x


class SelfAttentionPooling(nn.Module):
	"""Additive SAP: e_t = v^T tanh(W h_t); pad positions masked before softmax."""

	def __init__(self, d_model: int):
		super().__init__()
		self.W = nn.Linear(d_model, d_model)
		self.v = nn.Linear(d_model, 1, bias=False)

	def forward(
		self, x: torch.Tensor, lengths: torch.Tensor | None = None
	) -> torch.Tensor:
		# x: (B, T, D) -> utterance embedding (B, D)
		h = torch.tanh(self.W(x))
		e = self.v(h).squeeze(-1)
		if lengths is not None:
			pad_mask = lengths_to_padding_mask(lengths, x.size(1))
			e = e.masked_fill(pad_mask, torch.finfo(e.dtype).min)
		w = F.softmax(e, dim=1).unsqueeze(-1)
		return (x * w).sum(dim=1)


class AMSoftmax(nn.Module):
	"""Additive Margin Softmax on L2-normalized embeddings and class weights."""

	def __init__(
		self,
		in_features: int,
		n_classes: int,
		margin: float = 0.35,
		scale: float = 30.0,
	):
		super().__init__()
		self.margin = margin
		self.scale = scale
		self.weight = nn.Parameter(torch.empty(n_classes, in_features))
		nn.init.xavier_uniform_(self.weight)

	def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
		emb_norm = F.normalize(emb)
		w_norm = F.normalize(self.weight, dim=1)
		cosine = F.linear(emb_norm, w_norm)
		phi = cosine - self.margin
		one_hot = F.one_hot(labels, num_classes=cosine.size(1)).to(cosine.dtype)
		logits = torch.where(one_hot.bool(), phi, cosine)
		return F.cross_entropy(logits * self.scale, labels)

	def infer_logits(self, emb: torch.Tensor) -> torch.Tensor:
		emb_norm = F.normalize(emb)
		w_norm = F.normalize(self.weight, dim=1)
		return self.scale * F.linear(emb_norm, w_norm)


class Classifier(nn.Module):
	def __init__(
		self,
		d_model=80,
		n_spks=600,
		dropout=0.1,
		num_layers=2,
		n_heads=4,
		ffn_expansion=6,
		conv_kernel_size=31,
		am_margin=0.35,
		am_scale=30.0,
	):
		super().__init__()
		self.prenet = nn.Linear(40, d_model)
		self.encoder = ConformerEncoder(
			num_layers=num_layers,
			d_model=d_model,
			n_heads=n_heads,
			ffn_expansion=ffn_expansion,
			conv_kernel_size=conv_kernel_size,
			dropout=dropout,
		)
		self.sap = SelfAttentionPooling(d_model)
		self.post_net = nn.Sequential(
			nn.Linear(d_model, d_model),
			nn.Sigmoid(),
		)
		self.am_softmax = AMSoftmax(
			d_model, n_spks, margin=am_margin, scale=am_scale
		)

	def encode(self, mels, lengths=None):
		"""Return speaker embedding (B, D) before AM-Softmax."""
		out = self.prenet(mels)
		key_padding_mask = None
		if lengths is not None:
			key_padding_mask = lengths_to_padding_mask(lengths, out.size(1))
		out = self.encoder(out, key_padding_mask=key_padding_mask)
		stats = self.sap(out, lengths)
		return self.post_net(stats)

	def forward(self, mels, lengths=None):
		"""Inference / validation logits (B, n_spks)."""
		return self.am_softmax.infer_logits(self.encode(mels, lengths))

# %% [markdown] {"id":"W7yX8JinM5Ly","jupyter":{"outputs_hidden":false}}
# # Learning rate schedule
# - For transformer architecture, the design of learning rate schedule is different from that of CNN.
# - Previous works show that the warmup of learning rate is useful for training models with transformer architectures.
# - The warmup schedule
#   - Set learning rate to 0 in the beginning.
#   - The learning rate increases linearly from 0 to initial learning rate during warmup period.

# %% [code] {"id":"ykt0N1nVJJi2","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:31.021772Z","iopub.execute_input":"2026-05-29T01:55:31.022089Z","iopub.status.idle":"2026-05-29T01:55:31.034847Z","shell.execute_reply.started":"2026-05-29T01:55:31.022059Z","shell.execute_reply":"2026-05-29T01:55:31.034224Z"}}
import math

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
	optimizer: Optimizer,
	num_warmup_steps: int,
	num_training_steps: int,
	num_cycles: float = 0.5,
	last_epoch: int = -1,
):
	"""
	Create a schedule with a learning rate that decreases following the values of the cosine function between the
	initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the
	initial lr set in the optimizer.

	Args:
		optimizer (:class:`~torch.optim.Optimizer`):
		The optimizer for which to schedule the learning rate.
		num_warmup_steps (:obj:`int`):
		The number of steps for the warmup phase.
		num_training_steps (:obj:`int`):
		The total number of training steps.
		num_cycles (:obj:`float`, `optional`, defaults to 0.5):
		The number of waves in the cosine schedule (the defaults is to just decrease from the max value to 0
		following a half-cosine).
		last_epoch (:obj:`int`, `optional`, defaults to -1):
		The index of the last epoch when resuming training.

	Return:
		:obj:`torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
	"""
	def lr_lambda(current_step):
		# Warmup
		if current_step < num_warmup_steps:
			return float(current_step) / float(max(1, num_warmup_steps))
		# decadence
		progress = float(current_step - num_warmup_steps) / float(
			max(1, num_training_steps - num_warmup_steps)
		)
		return max(
			0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
		)

	return LambdaLR(optimizer, lr_lambda, last_epoch)

# %% [markdown] {"id":"-LN2XkteM_uH","jupyter":{"outputs_hidden":false}}
# # Model Function
# - Model forward function.

# %% [code] {"id":"N-rr8529JMz0","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:31.035736Z","iopub.execute_input":"2026-05-29T01:55:31.036008Z","iopub.status.idle":"2026-05-29T01:55:31.048407Z","shell.execute_reply.started":"2026-05-29T01:55:31.035962Z","shell.execute_reply":"2026-05-29T01:55:31.047795Z"}}
import torch


def model_fn(batch, model, criterion, device):
    """Forward a batch through the model (Boss: AM-Softmax loss)."""
    mels, labels, lengths = batch
    mels = mels.to(device)
    labels = labels.to(device)
    lengths = lengths.to(device)
    emb = model.encode(mels, lengths)
    loss = model.am_softmax(emb, labels)
    logits = model.am_softmax.infer_logits(emb)
    preds = logits.argmax(1)
    accuracy = torch.mean((preds == labels).float())
    return loss, accuracy

# %% [markdown] {"id":"cwM_xyOtNCI2","jupyter":{"outputs_hidden":false}}
# # Validate
# - Calculate accuracy of the validation set.

# %% [code] {"id":"YAiv6kpdJRTJ","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:31.049410Z","iopub.execute_input":"2026-05-29T01:55:31.049737Z","iopub.status.idle":"2026-05-29T01:55:31.061611Z","shell.execute_reply.started":"2026-05-29T01:55:31.049702Z","shell.execute_reply":"2026-05-29T01:55:31.060778Z"}}
from tqdm import tqdm
import torch


def valid(dataloader, model, criterion, device): 
	"""Validate on validation set."""

	model.eval()
	running_loss = 0.0
	pbar = tqdm(total=len(dataloader.dataset), ncols=0, desc="Valid", unit=" uttr")

	total = 0
	correct = 0
	for batch in dataloader:
		with torch.no_grad():
			loss, accuracy = model_fn(batch, model, criterion, device)
			_, labels, _ = batch
			n = labels.size(0)
			running_loss += loss.item() * n
			total += n
			correct += accuracy.item() * n

		pbar.update(n)
		pbar.set_postfix(
			loss=f"{running_loss / max(total, 1):.2f}",
			accuracy=f"{correct / max(total, 1):.2f}",
		)

	pbar.close()
	model.train()

	return correct / max(total, 1)

# %% [markdown] {"id":"g6ne9G-eNEdG","jupyter":{"outputs_hidden":false}}
# # Main function

# %% [code] {"id":"Usv9s-CuJSG7","outputId":"ae9e1044-1a74-4e50-f387-81c6fd247a0d","execution":{"iopub.status.busy":"2026-05-29T01:55:31.062951Z","iopub.execute_input":"2026-05-29T01:55:31.063665Z","iopub.status.idle":"2026-05-29T01:55:34.799420Z","shell.execute_reply.started":"2026-05-29T01:55:31.063635Z","shell.execute_reply":"2026-05-29T01:55:34.798072Z"},"jupyter":{"outputs_hidden":false}}
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split


def parse_args():
	"""arguments"""
	config = {
		"data_dir": "./Dataset",
		"save_path": "model.ckpt",
		"batch_size": 32,
		"n_workers": 8,
		"valid_steps": 2000,
		"warmup_steps": 1500,
		"save_steps": 10000,
		"total_steps": 100000,
		"segment_len": 128,
		"split_seed": 87,
		"num_layers": 2,
		"n_heads": 4,
		"ffn_expansion": 6,
		"conv_kernel_size": 31,
		"dropout": 0.1,
		"am_margin": 0.35,
		"am_scale": 30.0,
	}

	return config


def main(
	data_dir,
	save_path,
	batch_size,
	n_workers,
	valid_steps,
	warmup_steps,
	total_steps,
	save_steps,
	segment_len=128,
	split_seed=87,
	num_layers=2,
	n_heads=4,
	ffn_expansion=6,
	conv_kernel_size=31,
	dropout=0.1,
	am_margin=0.35,
	am_scale=30.0,
):
	"""Main function."""
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"[Info]: Use {device} now!")

	train_loader, valid_loader, speaker_num = get_dataloader(
		data_dir, batch_size, n_workers, segment_len=segment_len, split_seed=split_seed
	)
	train_iterator = iter(train_loader)
	print(f"[Info]: Finish loading data!",flush = True)

	model = Classifier(
		n_spks=speaker_num,
		num_layers=num_layers,
		n_heads=n_heads,
		ffn_expansion=ffn_expansion,
		conv_kernel_size=conv_kernel_size,
		dropout=dropout,
		am_margin=am_margin,
		am_scale=am_scale,
	).to(device)
	optimizer = AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
	scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
	print(f"[Info]: Finish creating model!",flush = True)

	best_accuracy = -1.0
	best_state_dict = None

	pbar = tqdm(total=valid_steps, ncols=0, desc="Train", unit=" step")

	for step in range(total_steps):
		# Get data
		try:
			batch = next(train_iterator)
		except StopIteration:
			train_iterator = iter(train_loader)
			batch = next(train_iterator)

		loss, accuracy = model_fn(batch, model, criterion, device)
		batch_loss = loss.item()
		batch_accuracy = accuracy.item()

		# Updata model
		loss.backward()
		optimizer.step()
		scheduler.step()
		optimizer.zero_grad()

		# Log
		pbar.update()
		pbar.set_postfix(
			loss=f"{batch_loss:.2f}",
			accuracy=f"{batch_accuracy:.2f}",
			step=step + 1,
		)

		# Do validation
		if (step + 1) % valid_steps == 0:
			pbar.close()

			valid_accuracy = valid(valid_loader, model, criterion, device)

			# keep the best model
			if valid_accuracy > best_accuracy:
				best_accuracy = valid_accuracy
				best_state_dict = model.state_dict()

			pbar = tqdm(total=valid_steps, ncols=0, desc="Train", unit=" step")

		# Save the best model so far.
		if (step + 1) % save_steps == 0 and best_state_dict is not None:
			torch.save(best_state_dict, save_path)
			pbar.write(f"Step {step + 1}, best model saved. (accuracy={best_accuracy:.4f})")

	pbar.close()

	# 训练结束再存一次 best，避免最后一步未落在 save_steps 上
	if best_state_dict is not None:
		torch.save(best_state_dict, save_path)
		print(f"[Info]: Final best model saved to {save_path} (accuracy={best_accuracy:.4f})")


if __name__ == "__main__":
	main(**parse_args())

# %% [markdown] {"id":"NLatBYAhNNMx","jupyter":{"outputs_hidden":false}}
# # Inference
# 
# ## Dataset of inference

# %% [markdown] {"id":"tl0WnYwxNK_S","jupyter":{"outputs_hidden":false}}
# ## Inference (dataset + main)
# 整段推理代码在同一 cell，统一 4 空格缩进，避免 Kaggle Tab/空格混用报错。

# %% [code] {"id":"i8SAbuXEJb2A","outputId":"5dbe7c78-734e-48f7-bf8a-7f05923a4d72","jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:34.802048Z","iopub.status.idle":"2026-05-29T01:55:34.802406Z","shell.execute_reply.started":"2026-05-29T01:55:34.802244Z","shell.execute_reply":"2026-05-29T01:55:34.802279Z"}}
import os
import gc
import json
import csv
from pathlib import Path
from tqdm.notebook import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


class InferenceDataset(Dataset):
    """测试集：整段 mel，不裁剪；变长由 collate pad + lengths 处理。"""

    def __init__(self, data_dir):
        testdata_path = Path(data_dir) / "testdata.json"
        metadata = json.load(testdata_path.open())
        self.data_dir = data_dir
        self.data = metadata["utterances"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        utterance = self.data[index]
        feat_path = utterance["feature_path"]
        mel = torch.load(os.path.join(self.data_dir, feat_path))
        mel = torch.FloatTensor(mel)
        return feat_path, mel


def inference_collate_batch(batch):
    feat_paths, mels = zip(*batch)
    lengths = torch.tensor([m.shape[0] for m in mels], dtype=torch.long)
    mels = pad_sequence(list(mels), batch_first=True, padding_value=-20)
    return feat_paths, mels, lengths


def parse_inference_args():
    """Inference config — model hyperparams must match training."""
    config = {
        "data_dir": "./Dataset",
        "model_path": "./model.ckpt",
        "output_path": "./output.csv",
        "batch_size": 1,
        "num_layers": 2,
        "n_heads": 4,
        "ffn_expansion": 6,
        "conv_kernel_size": 31,
        "dropout": 0.1,
        "am_margin": 0.35,
        "am_scale": 30.0,
    }
    return config


def main_inference(
    data_dir,
    model_path,
    output_path,
    batch_size=1,
    num_layers=2,
    n_heads=4,
    ffn_expansion=6,
    conv_kernel_size=31,
    dropout=0.1,
    am_margin=0.35,
    am_scale=30.0,
):
    """Main function."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info]: Use {device} now!")

    mapping_path = Path(data_dir) / "mapping.json"
    mapping = json.load(mapping_path.open())

    dataset = InferenceDataset(data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        collate_fn=inference_collate_batch,
    )
    print(f"[Info]: Finish loading data!", flush=True)

    speaker_num = len(mapping["id2speaker"])
    model = Classifier(
        n_spks=speaker_num,
        num_layers=num_layers,
        n_heads=n_heads,
        ffn_expansion=ffn_expansion,
        conv_kernel_size=conv_kernel_size,
        dropout=dropout,
        am_margin=am_margin,
        am_scale=am_scale,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"[Info]: Finish creating model!", flush=True)

    results = [["Id", "Category"]]
    for feat_paths, mels, lengths in tqdm(dataloader):
        with torch.no_grad():
            mels = mels.to(device)
            lengths = lengths.to(device)
            outs = model(mels, lengths)
            preds = outs.argmax(1).cpu().numpy()
            for feat_path, pred in zip(feat_paths, preds):
                results.append([feat_path, mapping["id2speaker"][str(pred)]])

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(results)


if __name__ == "__main__":
    main_inference(**parse_inference_args())

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-05-29T01:55:34.803400Z","iopub.status.idle":"2026-05-29T01:55:34.803621Z","shell.execute_reply.started":"2026-05-29T01:55:34.803514Z","shell.execute_reply":"2026-05-29T01:55:34.803526Z"}}
!rm -r Dataset 
#for the usage of "Save Version", only save the output needed to reduce the waiting time