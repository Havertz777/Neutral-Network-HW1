from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        self.layers = []
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            layer.W = param_list[i + 2]['W']
            layer.b = param_list[i + 2]['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = param_list[i + 2]['weight_decay']
            layer.weight_decay_lambda = param_list[i+2]['lambda']
            if self.act_func == 'Logistic':
                raise NotImplementedError
            elif self.act_func == 'ReLU':
                layer_f = ReLU()
            self.layers.append(layer)
            if i < len(self.size_list) - 2:
                self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    CNN model: Conv2D(1,6,5,stride=2) + ReLU + Flatten + Linear(864,128) + ReLU + Linear(128,10)
    Input: [batch, 784] — flattened 28x28 images
    """
    def __init__(self):
        self.conv = conv2D(1, 6, 5, stride=2)
        self.relu1 = ReLU()
        self.fc1 = Linear(864, 128)
        self.relu2 = ReLU()
        self.fc2 = Linear(128, 10)
        self.layers = [self.conv, self.relu1, self.fc1, self.relu2, self.fc2]
        self.conv_shape = None

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        batch_size = X.shape[0]
        x = X.reshape(batch_size, 1, 28, 28)
        x = self.conv(x)
        x = self.relu1(x)
        self.conv_shape = x.shape
        x = x.reshape(batch_size, -1)
        x = self.fc1(x)
        x = self.relu2(x)
        x = self.fc2(x)
        return x

    def backward(self, loss_grad):
        grad = loss_grad
        grad = self.fc2.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.fc1.backward(grad)
        grad = grad.reshape(self.conv_shape)
        grad = self.relu1.backward(grad)
        grad = self.conv.backward(grad)
        return grad

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            saved = pickle.load(f)
        self.__init__()
        idx = 0
        for layer in self.layers:
            if layer.optimizable:
                layer.W = saved[idx]['W']
                layer.b = saved[idx]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                idx += 1

    def save_model(self, save_path):
        param_list = []
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W': layer.params['W'], 'b': layer.params['b']})
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)