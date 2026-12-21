import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearLayer(nn.Module):
    """
        A flexible linear block that encapsulates a fully connected layer with optional
        Dropout, Batch Normalization, and Activation functions.

        Args:
            input_dim (int): Dimension of the input features.
            output_dim (int): Dimension of the output features.
            dropout (float): Dropout probability. Default: 0.
            norm (bool): Whether to apply Batch Normalization (1D). Default: False.
            activation (str, optional): Name of the activation function ('relu', 'sigmoid', 'tanh', 'leaky_relu').
    """
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0, norm: bool = False, activation=None):
        super(LinearLayer, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

        # Initialize Dropout if probability > 0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # Initialize Batch Normalization if requested
        self.norm = nn.BatchNorm1d(output_dim) if norm else None
        # self.norm = nn.LayerNorm(output_dim) if norm else None

        # Initialize Activation
        self.act = None
        if activation is not None:
            if activation == 'relu':
                self.act = nn.ReLU()
            elif activation == 'sigmoid':
                self.act = torch.sigmoid
            elif activation == 'tanh':
                self.act = torch.tanh
            elif activation == 'leaky_relu':
                self.act = nn.LeakyReLU()

    def forward(self, input_x):
        """Forward pass: Linear -> Norm -> Activation -> Dropout"""
        x = self.fc(input_x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


class Encoder(nn.Module):
    """
        Encoder module for the Autoencoder architecture.
        Projects high-dimensional input data into a lower-dimensional latent space.

        Structure:
            - FeatureEncoder: A sequence of LinearLayers to extract features.
            - LatentPredictor: A final projection block to produce the latent embedding.
    """
    def __init__(self, input_dim, hidden_dims, latent_dim, activation):
        super(Encoder, self).__init__()
        # Build the initial feature extraction layers
        self.FeatureEncoder = nn.ModuleList([LinearLayer(input_dim, hidden_dims[0],
                                                         dropout=0.2,
                                                         norm=True, activation=activation)])

        # Build subsequent hidden layers
        for i in range(len(hidden_dims) - 1):
            self.FeatureEncoder.append(LinearLayer(hidden_dims[i], hidden_dims[i + 1],
                                                   dropout=0.2,
                                                   norm=True, activation=activation))

        # Final projection to latent space (Linear -> BN -> ReLU -> Dropout)
        self.LatentPredictor = nn.Sequential(nn.Linear(hidden_dims[-1], latent_dim),
                                             nn.BatchNorm1d(latent_dim),
                                             # nn.LayerNorm(latent_dim),
                                             nn.ReLU(),
                                             nn.Dropout(0.2))

    def forward(self, x):
        for layer in self.FeatureEncoder:
            x = layer(x)
        x = self.LatentPredictor(x)
        return x


class Decoder(nn.Module):
    """
        Decoder module for the Autoencoder architecture.
        Reconstructs the original input data from the latent representation.

        Structure:
            - FeatureDecoder: A sequence of LinearLayers (dimensions reversed).
            - ReconsPredictor: Final layer to map back to original input dimension.
    """
    def __init__(self, latent_dim, hidden_dims, output_dim, activation):
        super(Decoder, self).__init__()
        # Reverse hidden dimensions for decoding path
        reversed_dims = list(reversed(hidden_dims))

        # Build decoding layers
        self.FeatureDecoder = nn.ModuleList([LinearLayer(latent_dim, reversed_dims[0],
                                                         dropout=0.1,
                                                         norm=True,
                                                         activation=activation)])
        for i in range(len(reversed_dims) - 1):
            self.FeatureDecoder.append(LinearLayer(reversed_dims[i], reversed_dims[i + 1],
                                                   dropout=0.1,
                                                   norm=True,
                                                   activation=activation))

        # Final reconstruction layer
        self.ReconsPredictor = LinearLayer(reversed_dims[-1], output_dim)

    def forward(self, x):
        for layer in self.FeatureDecoder:
            x = layer(x)
        x = self.ReconsPredictor(x)
        return x


class ResClassifier_MME_L2(nn.Module):
    """
        AIO classifier.

        Reference:
            Zang, Zelin, et al. "Boosting novel category discovery over domains with
            soft contrastive learning and all in one classifier."
            Proceedings of the IEEE/CVF International Conference on Computer Vision. 2023.

        Args:
            input_size (int): Dimension of input features.
            hidden_dim (int): Dimension of the hidden layer.
            num_classes (int): Twice the number of target classes.
            temp (float): Temperature scaling factor for the output.
            norm (bool): Whether to normalize the input features before classification.
    """
    def __init__(self, input_size=2048, hidden_dim=4096, num_classes=12, temp=0.05, norm=True):
        super(ResClassifier_MME_L2, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=False)
        self.relu = nn.ReLU()
        self.norm = norm
        self.tmp = temp

    def forward(self, x, return_feat=False):
        """
            Args:
                x (Tensor): Input tensor.
                return_feat (bool): If True, returns the input features instead of logits.
        """
        if return_feat:
            return x

        # Apply L2 normalization to input features if enabled
        if self.norm:
            x = F.normalize(x)
            x = self.fc1(x) / self.tmp
            x = self.fc2(self.relu(x))
        else:
            x = self.fc1(x) / self.tmp
            x = self.fc2(torch.sigmoid(x))
        return x

    def weight_norm(self):
        """
            Normalize the weights of the first fully connected layer (fc1).
        """
        w = self.fc1.weight.data
        norm = w.norm(p=2, dim=1, keepdim=True)
        self.fc1.weight.data = w.div(norm.expand_as(w))

    def weight_norm_half(self):
        """
            Same as weight_norm but converts weights to HalfTensor (FP16) for mixed precision.
        """
        w = self.fc1.weight.data
        norm = w.norm(p=2, dim=1, keepdim=True)
        self.fc1.weight.data = w.div(norm.expand_as(w)).type(torch.HalfTensor).cuda()

    def weights_init(self):
        """Initializes weights with a normal distribution."""
        self.fc1.weight.data.normal_(0.0, 0.1)


class mlp(nn.Module):
    """
        Multi-Layer Perceptron (MLP) projection head.
    """
    def __init__(self, in_dim, hidden_mlp=1024, feat_dim=16):
        super(mlp, self).__init__()
        self.projection_head = nn.Sequential(
            nn.Linear(in_dim, hidden_mlp),
            nn.BatchNorm1d(hidden_mlp),
            nn.LeakyReLU(negative_slope=0.05),
            nn.Linear(hidden_mlp, feat_dim))

    def forward(self, x):
        before_cls_feat = self.projection_head(x)
        return before_cls_feat


class AutoEncoder(nn.Module):
    """
        A standard Autoencoder wrapper combining the Encoder and Decoder modules.

        Args:
            input_dim (int): Dimension of original input data (e.g., number of genes).
            hidden_dims (list): List of dimensions for hidden layers.
            latent_dim (int): Dimension of the bottleneck (embedding) layer.
            activation (str): Activation function to use.
    """
    def __init__(self, input_dim, hidden_dims, latent_dim, activation='relu'):
        super(AutoEncoder, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim, activation)
        self.decoder = Decoder(latent_dim, hidden_dims, input_dim, activation)

    def forward(self, x):
        """
            Returns:
                    latent: Low-dimensional embedding.
                    recon: Reconstructed input data.
        """
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return latent, recon