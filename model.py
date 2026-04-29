import torch
import torch.nn as nn

class CLIPCaptionModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.hidden_dim = 768
        self.clip_proj = nn.Linear(512, 768)

        self.embedding = nn.Embedding(vocab_size, 768)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=768,
            nhead=8,
            batch_first=True
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=4
        )

        self.output = nn.Linear(768, vocab_size)

    def forward(self, clip_feat, captions):
        clip_feat = self.clip_proj(clip_feat).unsqueeze(1)
        caption_emb = self.embedding(captions)

        seq_len = captions.size(1)

        tgt_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=captions.device),
            diagonal=1
        ).bool()

        decoded = self.decoder(
            tgt=caption_emb,
            memory=clip_feat,
            tgt_mask=tgt_mask
        )

        return self.output(decoded)