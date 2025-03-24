import torch 
import torch.nn as nn 

from src.core import register


__all__ = ['Classification', 'ClassHead']
# __all__ = ['Classification', 'FuzzyClassHead']

@register
class Classification(nn.Module):
    __inject__ = ['backbone', 'head']

    def __init__(self, backbone: nn.Module, head: nn.Module=None):
        super().__init__()
        
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        x = self.backbone(x)

        if self.head is not None:
            x = self.head(x)

        return x 


@register
class ClassHead(nn.Module):
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(hidden_dim, num_classes)  

    def forward(self, x):
        x = x[0] if isinstance(x, (list, tuple)) else x 
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.proj(x)
        return x 

# import torch.nn.functional as F
# @register
# class FuzzyClassHead(nn.Module):
#     def __init__(self, hidden_dim, num_classes, fuzzy_matrix):
#         """
#         Fuzzy-based classification head.

#         Args:
#             hidden_dim (int): The dimension of input features.
#             num_classes (int): The number of classes.
#             fuzzy_matrix (torch.Tensor): The (num_classes, hidden_dim) fuzzy similarity matrix.
#         """
#         super().__init__()
#         self.pool = nn.AdaptiveAvgPool2d(1)
#         self.proj = nn.Linear(hidden_dim, num_classes)  
#         self.fuzzy_matrix = fuzzy_matrix  # B matrix (num_classes, hidden_dim)

#     def forward(self, x):
#         x = x[0] if isinstance(x, (list, tuple)) else x 
#         x = self.pool(x)
#         x = x.reshape(x.shape[0], -1)

#         # Step 1: Compute raw class scores
#         class_scores = self.proj(x)  # Shape: [batch_size, num_classes]

#         # Step 2: Compute fuzzy similarity (A 对 B 的贴合度)
#         similarity_scores = self.fuzzy_similarity(x)  # Shape: [batch_size, num_classes]

#         # Step 3: Combine class scores with fuzzy similarity
#         final_scores = class_scores * similarity_scores  

#         return final_scores

#     def fuzzy_similarity(self, x):
#         """
#         Compute similarity between feature vector A and the global fuzzy matrix B.

#         Args:
#             x (torch.Tensor): Feature vector (A), shape [batch_size, hidden_dim]

#         Returns:
#             torch.Tensor: Similarity score vector, shape [batch_size, num_classes]
#         """
#         # Normalize A and B to compute cosine similarity
#         x = F.normalize(x, p=2, dim=1)  
#         fuzzy_matrix = F.normalize(self.fuzzy_matrix, p=2, dim=1)

#         # Cosine similarity as the fuzzy membership function
#         similarity_scores = torch.matmul(x, fuzzy_matrix.T)  # Shape: [batch_size, num_classes]

#         return similarity_scores