"""VAE — encoder, reparameterisation, decoder."""

import prometheus as p

from .base import Model, activation


# exp(logvar) is the unstable step in a VAE. If logvar drifts positive the
# variance and its gradient explode -- measured here, logvar reached +16, so
# exp(logvar) was about 9e6 and the gradient on fc_logvar reached 9e5, taking
# the loss to 89045. Every practical implementation clamps it; the bound below
# covers a standard deviation from about 7e-3 to about 150, which is wider than
# any useful latent scale.
LOGVAR_MIN = -10.0
LOGVAR_MAX = 10.0


class VAE(Model):
    """Variational autoencoder over flat vectors.

        VAE(input_dim, latent_dim, hidden_dims=[128])

    forward(x) returns (reconstruction, mu, logvar). The caller needs all three
    because the loss has two terms:

        recon = mse_loss(reconstruction, x)          (or bce for [0,1] data)
        kl    = -0.5 * mean(1 + logvar - mu^2 - exp(logvar))
        loss  = recon + beta * kl

    kl_loss() below computes that second term from the ops, so it stays in the
    autograd graph.

    The reparameterisation draws eps ~ N(0, 1) and forms z = mu + exp(0.5 *
    logvar) * eps. eps is a constant with respect to the parameters, so it is
    created without requires_grad and the gradient flows through mu and logvar
    only -- which is the entire point of the trick.
    """

    def __init__(self, input_dim, latent_dim, hidden_dims=(128,),
                 activation_name="relu"):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = list(hidden_dims)

        # ---- encoder ----
        dims = [input_dim] + self.hidden_dims
        self.encoder = []
        for i in range(len(dims) - 1):
            lin = self.add("enc_linear%d" % (i + 1), p.Linear(dims[i], dims[i + 1]))
            act = self.add("enc_%s%d" % (activation_name, i + 1),
                           activation(activation_name))
            self.encoder += [lin, act]

        self.fc_mu = self.add("fc_mu", p.Linear(dims[-1], latent_dim))
        self.fc_logvar = self.add("fc_logvar", p.Linear(dims[-1], latent_dim))

        # ---- decoder ----
        rev = [latent_dim] + list(reversed(self.hidden_dims))
        self.decoder = []
        for i in range(len(rev) - 1):
            lin = self.add("dec_linear%d" % (i + 1), p.Linear(rev[i], rev[i + 1]))
            act = self.add("dec_%s%d" % (activation_name, i + 1),
                           activation(activation_name))
            self.decoder += [lin, act]

        self.fc_out = self.add("dec_output", p.Linear(rev[-1], input_dim))
        self.out_act = self.add("sigmoid", p.Sigmoid())

    # ------------------------------------------------------------------ pieces
    def encode(self, x):
        """x -> (mu, logvar)"""
        for layer in self.encoder:
            x = layer.forward(x)
        return self.fc_mu.forward(x), self.fc_logvar.forward(x)

    def reparameterise(self, mu, logvar):
        """z = mu + exp(0.5 * logvar) * eps,  eps ~ N(0, 1)"""
        logvar = p.clip(logvar, LOGVAR_MIN, LOGVAR_MAX)
        std = p.exp_op(p.multiply(0.5, logvar))
        eps = p.Tensor.randn(mu.shape)        # constant: no requires_grad
        return p.add(mu, p.multiply(std, eps))

    def decode(self, z):
        for layer in self.decoder:
            z = layer.forward(z)
        return self.out_act.forward(self.fc_out.forward(z))

    # ----------------------------------------------------------------- forward
    def trace(self, x):
        """Encoder path, the latent pieces, then the decoder path."""
        out = []
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer.forward(h)
            out.append(("enc%d" % (i + 1), h))

        mu = self.fc_mu.forward(h)
        logvar = self.fc_logvar.forward(h)
        out.append(("mu", mu))
        out.append(("logvar", logvar))

        z = self.reparameterise(mu, logvar)
        out.append(("z", z))

        d = z
        for i, layer in enumerate(self.decoder):
            d = layer.forward(d)
            out.append(("dec%d" % (i + 1), d))

        rec = self.out_act.forward(self.fc_out.forward(d))
        out.append(("output", rec))
        return out

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        return self.decode(z), mu, logvar

    def kl_loss(self, mu, logvar):
        """-0.5 * mean(1 + logvar - mu^2 - exp(logvar)), built from ops.

        logvar is clamped first, for the same reason as in reparameterise:
        exp() of an unbounded logvar is what makes a VAE diverge.
        """
        logvar = p.clip(logvar, LOGVAR_MIN, LOGVAR_MAX)
        mu_sq = p.multiply(mu, mu)
        var = p.exp_op(logvar)
        inner = p.subtract(p.subtract(p.add(1.0, logvar), mu_sq), var)
        return p.multiply(-0.5, p.mean(inner, -1))


# ── the ELBO's KL term, and a convolutional VAE for images ───────────────────

def gaussian_kl(mu, logvar):
    """KL( N(mu, exp(logvar)) || N(0, 1) ), summed over every latent element of
    a sample and averaged over the batch (dim 0) -- the scaling of the ELBO.

    For one dimension the KL between two Gaussians has a closed form,
        0.5 * (mu^2 + sigma^2 - log sigma^2 - 1),
    so no sampling is needed: the term pulls each posterior towards the prior,
    the price for a latent space that can be sampled from. Averaging over the
    latent dims instead (as VAE.kl_loss does) divides it by their count and
    lets the reconstruction term dominate.
    """
    logvar = p.clip(logvar, LOGVAR_MIN, LOGVAR_MAX)
    inner = p.subtract(p.subtract(p.add(1.0, logvar), p.multiply(mu, mu)), p.exp_op(logvar))
    return p.multiply(-0.5 / mu.shape[0], p.sum(inner))


def silu(x):
    """x * sigmoid(x) (Swish): the activation diffusion models and VAEs use."""
    return p.multiply(x, p.sigmoid(x))


class _ConvGN:
    """Conv -> GroupNorm -> SiLU."""

    def __init__(self, conv, channels, groups=8):
        self.conv = conv
        self.norm = p.GroupNorm(groups, channels)

    def forward(self, x):
        return silu(self.norm.forward(self.conv.forward(x)))

    def parameters(self):
        return self.conv.parameters() + self.norm.parameters()

    def sublayers(self):
        return [self.conv, self.norm]


class ConvVAE(Model):
    """Convolutional VAE with a spatial latent: [B, 1, 32, 32] images <->
    [B, latent_channels, 8, 8] latents (4x fewer numbers with 4 channels).

        ConvVAE(in_channels=1, latent_channels=4, width=64)

    The encoder halves the size twice with stride-2 convs and gives a mean and
    a log-variance for every latent element; the decoder mirrors it with
    stride-2 transposed convs. The latent keeps its 8x8 layout, so a UNet can
    run on it: this is the compressor latent diffusion works inside (Stable
    Diffusion's is the same idea at 512x512 -> 64x64x4).

    forward(x) -> (logits, mu, logvar); decode() returns logits too, and
    sigmoid(logits) is the image in [0, 1]. loss() is the negative ELBO:
        BCE(x, x_hat) summed over pixels + beta * gaussian_kl(mu, logvar)
    beta = 1 is the true ELBO (samples from N(0, 1) look like data); a smaller
    beta trades that for sharper reconstructions.
    """

    def __init__(self, in_channels=1, latent_channels=4, width=64):
        super().__init__()
        w, h = width, width // 2
        self.in_channels, self.latent_channels = in_channels, latent_channels
        self.enc = [
            self.add("enc1", _ConvGN(p.Conv2D(in_channels, h, 3, 1, 1), h)),
            self.add("enc2", _ConvGN(p.Conv2D(h, w, 4, 2, 1), w)),        # 32 -> 16
            self.add("enc3", _ConvGN(p.Conv2D(w, w, 4, 2, 1), w)),        # 16 -> 8
            self.add("enc4", _ConvGN(p.Conv2D(w, w, 3, 1, 1), w)),
        ]
        self.to_mu = self.add("mu", p.Conv2D(w, latent_channels, 1))
        self.to_logvar = self.add("logvar", p.Conv2D(w, latent_channels, 1))
        self.dec = [
            self.add("dec1", _ConvGN(p.Conv2D(latent_channels, w, 3, 1, 1), w)),
            self.add("dec2", _ConvGN(p.Conv2D(w, w, 3, 1, 1), w)),
            self.add("dec3", _ConvGN(p.ConvTranspose2D(w, w, 4, 2, 1), w)),   # 8 -> 16
            self.add("dec4", _ConvGN(p.ConvTranspose2D(w, h, 4, 2, 1), h)),   # 16 -> 32
        ]
        self.out = self.add("out", p.Conv2D(h, in_channels, 3, 1, 1))

    def encode(self, x):
        """x -> (mu, logvar), each [B, latent_channels, H/4, W/4]."""
        for b in self.enc:
            x = b.forward(x)
        return self.to_mu.forward(x), self.to_logvar.forward(x)

    def reparameterise(self, mu, logvar):
        std = p.exp_op(p.multiply(0.5, p.clip(logvar, LOGVAR_MIN, LOGVAR_MAX)))
        eps = p.Tensor.randn(list(mu.shape))
        if mu.device == p.cuda:
            eps = eps.cuda()
        return p.add(mu, p.multiply(std, eps))

    def decode(self, z):
        """z -> logits; sigmoid(logits) is the image."""
        for b in self.dec:
            z = b.forward(z)
        return self.out.forward(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterise(mu, logvar)), mu, logvar

    def trace(self, x):
        out = []
        for i, b in enumerate(self.enc):
            x = b.forward(x)
            out.append(("enc%d" % (i + 1), x))
        mu, logvar = self.to_mu.forward(x), self.to_logvar.forward(x)
        out += [("mu", mu), ("logvar", logvar)]
        z = self.reparameterise(mu, logvar)
        out.append(("z", z))
        for i, b in enumerate(self.dec):
            z = b.forward(z)
            out.append(("dec%d" % (i + 1), z))
        out.append(("out", self.out.forward(z)))
        return out

    def loss(self, x, beta=1.0):
        """(total, reconstruction, kl), each a scalar tensor; total = rec + beta * kl.
        x holds pixel intensities in [0, 1]."""
        logits, mu, logvar = self.forward(x)
        # BCE per pixel, summed over a sample's pixels, averaged over the batch
        pixels = 1
        for d in list(x.shape)[1:]:
            pixels *= d
        rec = p.multiply(float(pixels), p.bce_loss(p.sigmoid(logits), x))
        kl = gaussian_kl(mu, logvar)
        return p.add(rec, p.multiply(beta, kl)), rec, kl
