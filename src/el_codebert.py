import torch
import torch.nn as nn
from transformers import RobertaPreTrainedModel, RobertaModel
from transformers.modeling_outputs import SequenceClassifierOutput

class ELCodeBERTForSequenceClassification(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config)
        
        # Bobot yang dapat dipelajari untuk ke-12 layer transformer encoder
        self.layer_weights = nn.Parameter(torch.ones(12))
        
        # Classification head yang mirip dengan RobertaClassificationHead
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)
        
        # Inisialisasi bobot model
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, **kwargs):
        # Umpan maju ke model dasar RoBERTa dengan mengambil semua hidden states
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True,
            return_dict=True
        )
        
        # Ambil hidden states dari ke-12 transformer blocks (lewatkan embedding awal)
        hidden_states = outputs.hidden_states[1:]
        
        # Ambil token [CLS] (token pertama di indeks 0) dari tiap layer
        cls_states = [state[:, 0, :] for state in hidden_states]
        
        # Tumpuk cls_states pada dimensi baru: (batch_size, 12, hidden_size)
        cls_stacked = torch.stack(cls_states, dim=1)
        
        # Normalisasikan bobot tiap layer dengan Softmax
        weights = torch.softmax(self.layer_weights, dim=0) # shape: (12,)
        
        # Hitung rata-rata tertimbang dari representasi CLS
        weights_unsqueezed = weights.unsqueeze(0).unsqueeze(-1) # shape: (1, 12, 1)
        aggregated_cls = torch.sum(cls_stacked * weights_unsqueezed, dim=1) # shape: (batch_size, hidden_size)
        
        # Proses klasifikasi (classification head)
        x = self.dropout(aggregated_cls)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        logits = self.out_proj(x)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=hidden_states,
            attentions=outputs.attentions
        )
