"""
Build an MLP in JAX from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_prng_key
import jax
import jax.numpy as jnp


def make_prng_key(seed):
    # TODO: wrap a Python integer seed into a JAX PRNG key (uint32 array of shape (2,))
    key = jax.random.PRNGKey(seed)
    return key

# Step 2 - split_prng_key
import jax

def split_prng_key(key, num):
    # TODO: split `key` into `num` independent subkeys and return them as a (num, 2) array.
    new_keys = jax.random.split(key, num)
    return new_keys

# Step 3 - sample_normal_matrix
import jax
import jax.numpy as jnp

def sample_normal_matrix(key, shape):
    # TODO: return a jnp array of the given shape with i.i.d. N(0,1) samples drawn from key
    array = jax.random.normal(key, shape)
    return  array

# Step 4 - sample_input_features
import jax
import jax.numpy as jnp

def sample_input_features(key, batch_size, num_features):
    """Sample a (batch_size, num_features) standard-normal feature batch."""
    # TODO: draw a batch of random input feature vectors from the PRNG key
    vectors = jax.random.normal(key, (batch_size, num_features))
    return vectors

# Step 5 - assign_class_labels
def assign_class_labels(inputs, num_classes):
    # TODO: return an int32 label per row using the first num_classes feature columns.
    sliced_inputs = inputs[:, :num_classes]
    index = jnp.argmax(sliced_inputs, axis=1)
    return index

# Step 6 - one_hot_encode_labels
def one_hot_encode_labels(labels, num_classes):
    # TODO: Convert a 1-D array of integer class indices into a 2-D one-hot matrix of shape (batch, num_classes).
    batch_size = labels.shape[0]
    enc_labels = jnp.zeros((batch_size, num_classes))
    for index, label in enumerate(labels):
        enc_labels = enc_labels.at[index, label].set(1)
    return enc_labels

# Step 7 - init_linear_layer
import jax
import jax.numpy as jnp

def init_linear_layer(key, in_dim, out_dim, scale=0.1):
    """Return {'W': (in_dim, out_dim), 'b': (out_dim,)} for one dense layer."""
    # TODO: sample W from a scaled normal and set b to zeros, return as a dict.
    w_out = sample_normal_matrix(key, (in_dim, out_dim)) * scale
    b = jnp.zeros((out_dim,))
    return {'W': w_out, 'b': b}

# Step 8 - init_mlp_params
def init_mlp_params(key, layer_sizes, scale=0.1):
    # TODO: build a list of per-layer parameter dicts from adjacent layer sizes.
    output_layers = []
    layers = len(layer_sizes) - 1
    subkeys = split_prng_key(key, layers)
    for i in range(layers):
        output_layers.append(init_linear_layer(subkeys[i], layer_sizes[i], layer_sizes[i + 1], scale))
    return output_layers

# Step 9 - linear_forward
def linear_forward(x, layer_params):
    # TODO: compute x @ W + b using layer_params['W'] and layer_params['b'].
    
    W = layer_params['W']
    b = layer_params['b']
    Y = x @ W + b
    return Y

# Step 10 - relu_activation
import jax.numpy as jnp


def relu_activation(x):
    """Apply the ReLU activation elementwise to a JAX array."""
    # TODO: return an array of the same shape with negatives replaced by zero.
    return jnp.maximum(x, 0)

# Step 11 - softmax_probabilities
import jax.numpy as jnp

def softmax_probabilities(logits):
    # TODO: convert logits into a numerically stable softmax along the last axis
    s_logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    exps = jnp.exp(s_logits)
    return exps / (jnp.sum(exps, axis=-1, keepdims=True))

# Step 12 - mlp_forward
def mlp_forward(params, x):
    # TODO: run x through all hidden layers with ReLU, then a final linear layer, returning logits.
    h = x
    for param in params[:-1]:
        h = relu_activation(linear_forward(h, param))
    out = linear_forward(h, params[-1])
    return out

# Step 13 - log_softmax_logits
def log_softmax_logits(logits):
    # TODO: return the numerically stable log-softmax of logits along the last axis.
    s_logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    exps = jnp.exp(s_logits)
    return s_logits - jnp.log((jnp.sum(exps, axis=-1, keepdims=True)))

# Step 14 - cross_entropy_loss
def cross_entropy_loss(logits, one_hot_targets):
    # TODO: return the mean cross-entropy between logits and one-hot targets
    log_probs = log_softmax_logits(logits)
    loss = one_hot_targets * log_probs
    sum_loss = jnp.sum(loss, axis=-1)
    flipped_sum_loss = -sum_loss
    return jnp.mean(flipped_sum_loss)

# Step 15 - classification_accuracy
import jax.numpy as jnp

def classification_accuracy(logits, labels):
    """Fraction of rows where argmax(logits) equals the integer label."""
    # TODO: compute predicted classes from logits and compare to labels
    pred = jnp.argmax(logits, axis=1)
    accuracy_score = (pred == labels)
    return jnp.sum(accuracy_score) / accuracy_score.size

# Step 16 - loss_fn_of_params
import jax
import jax.numpy as jnp

def loss_fn_of_params(params, x, one_hot_targets):
    # TODO: return scalar cross-entropy loss as a function of params, ready for jax.grad
    logits = mlp_forward(params, x)
    return cross_entropy_loss(logits, one_hot_targets)

# Step 17 - compute_param_grads
import jax
import jax.numpy as jnp

def compute_param_grads(params, x, one_hot_targets):
    # TODO: return grad of loss_fn_of_params w.r.t. params using jax.grad
    return jax.grad(loss_fn_of_params)(params, x, one_hot_targets)

# Step 18 - sgd_update_params
import jax
import jax.numpy as jnp

def sgd_update_params(params, grads, learning_rate):
    # TODO: apply one SGD step to every parameter using its gradient and a learning rate
    return jax.tree_util.tree_map(lambda p, g: p - learning_rate * g, params, grads)

# Step 19 - training_step
import jax
import jax.numpy as jnp

def training_step(params, x, one_hot_targets, learning_rate):
    # TODO: compute current loss + grads via the upstream helpers, then SGD-update params.
    loss = loss_fn_of_params(params, x, one_hot_targets)
    grads = compute_param_grads(params, x, one_hot_targets)
    updated_params = sgd_update_params(params, grads, learning_rate)
    return updated_params, loss

# Step 20 - train_mlp
def train_mlp(params, x, one_hot_targets, learning_rate, num_epochs):
    """Run num_epochs full-batch SGD updates and return the final params."""
    # TODO: run num_epochs full-batch SGD updates via training_step and return final params
    for _ in range(num_epochs):
        params, _ = training_step(params, x, one_hot_targets, learning_rate)
    return params

# Step 21 - predict_classes
def predict_classes(params, x):
    # TODO: run mlp_forward on x and return the argmax class index per row
    logits = mlp_forward(params, x)
    return jnp.argmax(logits, axis=1).astype(jnp.int32)

