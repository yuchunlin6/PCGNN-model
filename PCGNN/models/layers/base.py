"""
A full GN block has the following computation steps
 1. Compute updated edge attributes
 2. Aggregate edge attributes per node
 3. Compute updated node attributes
 4. Aggregate edge attributes globally
 5. Aggregate node attributes globally
 6. Compute updated global attribute
"""
from typing import Dict, Sequence

import tensorflow.compat.v1 as tf
from tensorflow.compat.v1.keras import regularizers, constraints, initializers
from tensorflow.compat.v1.keras.layers import Layer

from models.submodels import *
from crytall_pro.typing import OptStrOrCallable


class GraphNetworkLayer(Layer):
    """
    Implementation of a graph network layer. Current implementation is based on
    neural networks for each update function, and sum or mean for each
    aggregation function

    Method:
        call(inputs, mask=None): the logic of the layer, returns the final graph
        compute_output_shape(input_shape): compute static output shapes, returns list of tuple shapes
        build(input_shape): initialize the weights and biases for each function
        phi_e(inputs): update function for bonds and returns updated bond attribute e_p
        rho_e_v(e_p, inputs): aggregate updated bonds e_p to per atom attributes, b_e_p
        phi_v(b_e_p, inputs): update the atom attributes by the results from previous step b_e_p and all the inputs
            returns v_p.
        rho_e_u(e_p, inputs): aggregate bonds to global attribute
        rho_v_u(v_p, inputs): aggregate atom to global attributes
        get_config(): part of keras interface for serialization

    """

    def __init__(
        self,
        activation: OptStrOrCallable = None,
        use_bias: bool = True,
        kernel_initializer: OptStrOrCallable = "glorot_uniform",
        bias_initializer: OptStrOrCallable = "zeros",
        kernel_regularizer: OptStrOrCallable = None,
        bias_regularizer: OptStrOrCallable = None,
        activity_regularizer: OptStrOrCallable = None,
        kernel_constraint: OptStrOrCallable = None,
        bias_constraint: OptStrOrCallable = None,
        **kwargs,
    ):

        if "input_shape" not in kwargs and "input_dim" in kwargs:
            kwargs["input_shape"] = (kwargs.pop("input_dim"),)
        self.activation = get(activation)  # noqa
        self.use_bias = use_bias
        self.kernel_initializer = initializers.get(kernel_initializer)
        self.bias_initializer = initializers.get(bias_initializer)
        self.kernel_regularizer = regularizers.get(kernel_regularizer)
        self.bias_regularizer = regularizers.get(bias_regularizer)
        self.activity_regularizer = regularizers.get(activity_regularizer)
        self.kernel_constraint = constraints.get(kernel_constraint)
        self.bias_constraint = constraints.get(bias_constraint)
        super().__init__(**kwargs)

    def call(self, inputs: Sequence, mask=None) -> Sequence:

        stoi_p = self.phi_u_h(inputs) # the stoichiometry-to-descriptor map directly from data
        e_p = self.phi_e(inputs) # bond update
        b_ei_p = self.rho_e_v(e_p, inputs) # local pooling operation that takes the average of bonds that connect to the atom i
        v_p = self.phi_v(b_ei_p, inputs) # atom update
        b_e_p = self.rho_e_u(e_p, inputs) # local pooling operation that takes the average of bonds that connect to the atom i
        b_v_p = self.rho_v_u(v_p, inputs) # local pooling operation that takes the average of atom that connect to the atom i
        #u_p = self.phi_u(inputs) # global state update function
        #return [v_p, e_p, u_p, stoi_p]
        return [v_p, e_p, stoi_p, b_ei_p]

    def phi_u_h(self,inputs: Sequence) -> tf.Tensor:

        raise NotImplementedError

    def phi_e(self, inputs: Sequence) -> tf.Tensor:

        raise NotImplementedError

    def rho_e_v(self, e_p: tf.Tensor, inputs: Sequence) -> tf.Tensor:

        raise NotImplementedError

    def phi_v(self, b_ei_p: tf.Tensor, inputs: Sequence):

        raise NotImplementedError

    def rho_e_u(self, e_p: tf.Tensor, inputs: Sequence) -> tf.Tensor:

        raise NotImplementedError

    def rho_v_u(self, v_p: tf.Tensor, inputs: Sequence) -> tf.Tensor:

        raise NotImplementedError

    #def phi_u(self, b_e_p: tf.Tensor, b_v_p: tf.Tensor, inputs: Sequence) -> tf.Tensor:

        #raise NotImplementedError

    def get_config(self) -> Dict:
        """
        Part of keras layer interface, where the signature is converted into a dict
        Returns:
            configurational dictionary
        """
        config = {
            "activation":serialize(self.activation),
            "use_bias": self.use_bias,
            "kernel_initializer": initializers.serialize(self.kernel_initializer),
            "bias_initializer": initializers.serialize(self.bias_initializer),
            "kernel_regularizer": regularizers.serialize(self.kernel_regularizer),
            "bias_regularizer": regularizers.serialize(self.bias_regularizer),
            "activity_regularizer": regularizers.serialize(self.activity_regularizer),
            "kernel_constraint": constraints.serialize(self.kernel_constraint),
            "bias_constraint": constraints.serialize(self.bias_constraint),
        }

        base_config = super().get_config()
        return dict(list(base_config.items()) + list(config.items()))  # noqa
