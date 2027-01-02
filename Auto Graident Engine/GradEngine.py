import numpy as np

print("Autograd module loaded successfully.")

_grad_enable = True


class no_grad:
    def __enter__(self): # __enter__ is a context manger, using the keyword "with" will call the object
        global _grad_enable
        self.prev = _grad_enable
        _grad_enable = False

    def __exit__(self,exc_type,exc_val,exc_tb):
        global _grad_enable
        print("Auto-gradient is disabled")
        _grad_enable = self.prev
        return False


def unbroadcasting(grad,target_shape):  #collasping (l,n,m) -> (n,m) -> (m,)
    while grad.ndim > len(target_shape):
            grad = np.sum(grad,axis=0)
    for axis,size in enumerate(target_shape):
        if size == 1:                                 #collasping (1,n) -> (n,)
            grad = np.sum(grad,axis=axis,keepdims=True)
    return grad

def numeric_grad(function,*tensors, eps=1e-5,tolerance=1e-6):
    for t in tensors:
        t.zero_grad()
    out = function(*tensors)
    out.backward()

    for idx,t in enumerate(tensors):
        num_grad = np.zeros_like(t.data)
        for ix in np.ndindex(t.data.shape):
            orig = t.data[ix]

            t.data[ix] = orig + eps
            f_plus = function(*tensors).data.sum() # L = ∑out

            t.data[ix] = orig - eps
            f_minus = function(*tensors).data.sum()

            t.data[ix] = orig

            num_grad[ix] = np.float64(f_plus-f_minus)/ (2*eps)

        assert t.grad.shape == num_grad.shape, (f"Arg {idx} the shape of analytic gradient: {t.grad.shape} and The shape of numerical gradient {num_grad.shape} is mismatched")
        if not np.allclose(t.grad, num_grad ,atol=tolerance,rtol=1e-4):
            max_difference = np.max(np.abs(t.grad-num_grad))
            raise AssertionError(f"Arg {idx} grad mismatch max difference = {max_difference:3f}:\n"
                                f"analytic:{t.grad}\nnumerical:{num_grad}")
        
def cross_entropy(logits,targets):
        log_probs = logits.log_softmax(axis=-1)
        target_logits = log_probs[np.arange(len(targets)),targets]
        loss = - ( target_logits.mean() )
        return loss


class Tensor:

    def __init__(self, data, requires_grad=False, _children=()): #children is initalized as an empty set

        self.data = np.asarray(data,np.float64) #shallow copy of the array

        self.requires_grad = requires_grad

        self.grad = np.zeros_like(self.data) if requires_grad else None #zeros_like vs zeros(data.shape): zeros_like will inherit the dtype of data

        self._prev = set(_children) if requires_grad else set()

        self._backward = lambda: None #backward is an empty anynomus function as default,equal to def fn(): -> None

    def detach(self):
        return Tensor(self.data.copy(),requires_grad=False)




    def __add__(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other) #check and ensure same dtype

        req = _grad_enable and (self.requires_grad or other.requires_grad)

        out = Tensor(self.data + other.data ,requires_grad=req, _children=(self,other)) #adding


        if req:
            def backward():
                if self.requires_grad:
                    self.grad += unbroadcasting(out.grad,self.data.shape)
                if other.requires_grad:
                    other.grad += unbroadcasting(out.grad,other.data.shape)



            out._backward = backward
        return out



    def __mul__(self, other):

        other = other if isinstance(other, Tensor) else Tensor(other)

        req = _grad_enable and (self.requires_grad or other.requires_grad)

        out = Tensor(self.data*other.data ,requires_grad=req, _children=(self,other))


        if req:
            def backward(): #Careful to chain rule
                if self.requires_grad:
                    self.grad += unbroadcasting(out.grad*other.data,self.data.shape) # math deduced:∂(self.data)/∂(The most forward element := L) = other.data
                if other.requires_grad:
                    other.grad += unbroadcasting(out.grad*self.data,other.data.shape) # ∂(other.data)/∂(The most forward element := L) = self.data

                                                # ,where L = self.data*other.data

            out._backward = backward
        return out

    def __pow__(self,n):

        req = _grad_enable and self.requires_grad

        if isinstance(n, (int,float)):
            out = Tensor(self.data**n ,requires_grad=req, _children=(self,))
        else:
            raise TypeError
        if req:
            def backward():
                self.grad += (n*(self.data**(n-1))*out.grad) #chain rule again!


            out._backward = backward
        return out

    def __neg__(self):
        return self*-1

    def __sub__(self,other):
        return self + (-other)

    def __truediv__(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other**-1)

    def __radd__(self,other):
        return self + other
    def __rsub__(self,other):
        return other + (-self)
    def __rmul__(self, other):
        return self*other
    def __rtruediv__(self,other):
        return other * (self**-1)

    def __matmul__(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other)

        req = _grad_enable and (self.requires_grad or other.requires_grad)

        out = Tensor(self.data @ other.data ,requires_grad=req, _children=(self,other)) #(self,other) = (A,B)

        if req:
            def _backward():
                seed = out.grad
                if self.data.ndim >= 2 and other.data.ndim >= 2:
                    if self.requires_grad:
                        self.grad += unbroadcasting(out.grad @ np.swapaxes(other.data,-1,-2),self.data.shape)
                    if other.requires_grad:
                        other.grad += unbroadcasting(np.swapaxes(self.data,-1,-2) @ out.grad,other.data.shape)

                elif self.data.ndim == 1 and other.data.ndim==1:
                    if self.requries_grad:
                        other.grad += seed * self.data
                    if other.requires_grad:
                        self.grad += seed *  other.data

                elif self.data.ndim == 1:
                    if other.requires_grad:
                        other.grad += np.outer(self.data ,seed)
                    if self.requires_grad:
                        self.grad += seed @ np.swapaxes(other.data,-1,-2)

                else:
                    if other.requires_grad:
                            other.grad += np.einsum('...a,...ai ->i',seed,self.data)
                    if self.requires_grad: # Contract batch/leading dims (...) and axis (a) of seed (..., a) with self.grad (..., a, i) -> (i,) /It multiplies seed by self.grad across every element and adds everything up across (11, 22, 33, 44, A) until only a 1D vector of length I is left.
                        self.grad += seed[...,None] * other.data




            out._backward = _backward
        return out

    def exp(self):
        req = _grad_enable and self.requires_grad

        out = Tensor(np.exp(self.data)  ,requires_grad=req, _children=(self,))

        if req:
            def _backward():
                self.grad += out.grad*out.data

            out._backward = _backward
        return out

    def log(self):
        req = _grad_enable and self.requires_grad

        out = Tensor(np.log(self.data),requires_grad=req,_children=(self,))

        if req:
            def _backward():
                self.grad += out.grad*(self.data**-1)

            out._backward = _backward
        return out

    def tanh(self):
            req = _grad_enable and self.requires_grad
            out = Tensor(  np.tanh(self.data) ,requires_grad=req, _children=(self,))

            if req:
                def _backward():
                    self.grad += (1 - out.data**2)*out.grad

                out._backward = _backward
            return out

    def maximum(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other)

        req = _grad_enable and (self.requires_grad or other.requires_grad)

        out = Tensor(np.maximum(self.data,other.data),requires_grad=req,_children=(self,other))

        if req:
            def _backward():
             
                equal = (self.data==other.data)
                if self.requires_grad:
                    mask_self = (self.data>other.data) + 0.5*equal
                    self.grad += unbroadcasting(out.grad*mask_self,self.data.shape)

                if other.requires_grad:
                    mask_other = (other.data>self.data) + 0.5*equal
                    other.grad += unbroadcasting(out.grad*mask_other,other.data.shape)
            out._backward = _backward
        return out


    def sum(self, axis=None, keepdims=False):
        req = _grad_enable and self.requires_grad

        out = Tensor( self.data.sum(axis=axis, keepdims=keepdims) ,requires_grad=req, _children=(self,))

        if req:
            def _backward():
                if (axis is not None) and (not keepdims):
                    out.grad = np.expand_dims(out.grad,axis=axis) # expand dim (n,) back to (1,n) to prevent invalid gradient as (n,) will be broadcasted into (n,1)
                self.grad += out.grad

            out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        req = _grad_enable and self.requires_grad

        reduced = self.data.sum(axis=axis, keepdims=keepdims)
        count = self.data.size/reduced.size
        out = Tensor(  reduced/count,requires_grad=req, _children=(self,))

        if req:
            def _backward():
                if (axis is not None) and (not keepdims):
                        out.grad = np.expand_dims(out.grad,axis=axis) # expand dim (n,) back to (1,n) to prevent invalid gradient as (n,) will be broadcasted into (n,1)
                self.grad += out.grad/count

            out._backward = _backward
        return out

    def reshape(self,*shape):
        req = _grad_enable and self.requires_grad

        if len(shape) ==1 and isinstance(shape[0],(tuple,list)):
            shape = shape[0]

        out = Tensor(  self.data.reshape(shape) ,requires_grad=req, _children=(self,))

        if req:
            def _backward():
                self.grad += out.grad.reshape(self.data.shape)

            out._backward = _backward
        return out

    def transpose(self,*axes):
        req = _grad_enable and self.requires_grad

        if  len(axes) == 0 or (len(axes)==1 and axes[0] is None): #handle axis is None case
            axes = None
        elif len(axes) == 1 and isinstance(axes[0],(tuple,list)): #support both tuple and list
            axes = tuple(axes[0])

        inv_axes = None if axes is None else tuple(np.argsort([i % self.data.ndim for i in axes])) # e.g. -1%3 = 2 (nomralize neg values)
                                                                                                   #Invert axis permutation for backward
        out = Tensor(np.transpose(self.data,axes),requires_grad=req, _children=(self,))

        if req:
            def _backward():

                self.grad += np.transpose(out.grad,inv_axes)

            out._backward = _backward
        return out

    @property
    def T(self):
        return self.transpose()


    def __getitem__(self,idx):
        req = _grad_enable and self.requires_grad

        out_data = self.data[idx]
        out = Tensor(out_data,requires_grad=req, _children=(self,))

        if req:
            def _backward():
                np.add.at(self.grad,idx,out.grad)

            out._backward = _backward
        return out

    def relu(self):
        return self.maximum(0.0)

    def logsumexp(self,axis=-1,keepdims=False):
        m_keep = self.data.max(axis=axis,keepdims=True)

        m_out = self.data.max(axis=axis,keepdims=keepdims)


        shifted = self - m_keep

        log_part = shifted.exp().sum(axis=axis,keepdims=keepdims).log()
        out = log_part + m_out
        return out

    def softmax(self,axis=-1):
        m = self.data.max(axis=axis,keepdims=True)
        exps = (self - m).exp()
        out = (exps)/(exps.sum(axis=axis,keepdims=True))
        return out

    def log_softmax(self,axis=-1):
        return ( self - self.logsumexp(axis=axis,keepdims=True) )







        



    def backward(self)-> None:
        if not self.requires_grad:
            raise RuntimeError

        self.grad = np.ones_like(self.data)

        visited = set()

        topo = []

        def build_topo(v): #built a topological ordering of all node e.g. we have c=a*b, d = c*a

            if v not in visited: #check if any of node is already in the order

                visited.add(v)

                for parent in v._prev: #loop through all variables in the order d = c*a -> c= a*b

                    build_topo(parent) #recursion to pause the product in order to find its ingrident e.g. we pause d and we find that c and a are the ingrident

                topo.append(v) #It gives the forward order


        build_topo(self)

        for node in reversed(topo): #[d,c,b,a] backward order

            node._backward()

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = np.zeros_like(self.data)

class SGD:
    def __init__(self,parameters,lr):
        self.lr = lr
        self.parameters = list(parameters)
    def step(self):
            for p in self.parameters:
                if p.grad is not None:
                    p.data += - self.lr * p.grad

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()

class Linear:
    def __init__(self,in_features,out_features):
        self.w = Tensor(rng.normal(0,in_features**-0.5,size=(out_features,in_features)),requires_grad=True)
        self.b = Tensor(np.zeros(out_features),requires_grad=True)

    def __call__(self,x):
            return (x@self.w.T + self.b)

    def parameters(self):
        return [self.w,self.b]

rng = np.random.default_rng(0)

# T1: the famous extreme-logit test — must be finite, not NaN/inf
logits = np.array([[1000., -1000., 0.], [-5., 5., 0.]])
targets = np.array([0, 1])
loss = cross_entropy(Tensor(logits, requires_grad=True), targets)
assert np.isfinite(loss.data)

# T2: gradient check on extreme logits (grads should be ~0 for confident
# correct predictions, but finite-difference must still match)
x = Tensor(rng.normal(scale=50, size=(4, 3)), requires_grad=True)
t = np.array([0, 2, 1, 0])
numeric_grad(lambda z: cross_entropy(z, t), x)

# T3: log_softmax along axis=0 (not just -1), 2D
x2 = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
numeric_grad(lambda z: z.log_softmax(axis=0).sum(), x2)

# T4: closed-form gradient check for log_softmax
x3 = Tensor(rng.normal(size=(5, 6)), requires_grad=True)
x3.log_softmax(axis=-1).sum().backward()

# Option A: the property that's actually true
assert np.allclose(x3.grad.sum(axis=-1), 0, atol=1e-10)

# Option B: stronger — compare against the closed form directly
p = np.exp(x3.data - x3.data.max(axis=-1, keepdims=True))
p /= p.sum(axis=-1, keepdims=True)          # plain-numpy softmax of x3.data
assert np.allclose(x3.grad, 1 - x3.data.shape[-1] * p)

# T5: cross-entropy grad rows sum to zero across classes
x4 = Tensor(rng.normal(size=(7, 4)), requires_grad=True)
cross_entropy(x4, np.array([1, 0, 3, 2, 0, 1, 3])).backward()
assert np.allclose(x4.grad.sum(axis=-1), 0, atol=1e-10)

# T6: mean-vs-sum convention — loss must equal manual -mean(log_softmax)
x5 = Tensor(rng.normal(size=(6, 3)), requires_grad=True)
lp = x5.log_softmax(axis=-1)
manual = -(lp[np.arange(6), np.array([0, 2, 1, 0, 2, 1])]).data.mean()
assert np.isclose(cross_entropy(x5, np.array([0, 2, 1, 0, 2, 1])).data, manual)

# T7: tanh gradient check — composition with mul so a wrong local
# derivative can't hide behind a trivially-correct case
x6 = Tensor(rng.normal(size=(5, 4)), requires_grad=True)
numeric_grad(lambda z: (z * z.tanh()).sum(), x6)

# T8: tanh backward identity check — d/dx tanh(x) = 1 - tanh(x)^2,
# verified against plain numpy, no finite differences
x7 = Tensor(rng.normal(size=6), requires_grad=True)
x7.tanh().sum().backward()
assert np.allclose(x7.grad, 1 - np.tanh(x7.data)**2)

# T9: saturation — gradients must vanish (and stay finite) at extreme inputs
x8 = Tensor(np.array([-500.0, 0.0, 500.0]), requires_grad=True)
numeric_grad(lambda z: z.tanh().sum(), x8)

# T10: SGD converges a scalar to its minimum, and step() survives a mixed list
w = Tensor(10.0, requires_grad=True)
opt = SGD([w], lr=0.1)
for _ in range(200):
    opt.zero_grad()
    ((w - 3.0) ** 2).backward()
    opt.step()
assert abs(w.data - 3.0) < 1e-3

# T11: numeric gradient check through the FULL layer — W, b, and the transpose backward
layer = Linear(4, 3)
xb = Tensor(rng.normal(size=(5, 4)))          # input: no grad needed
numeric_grad(lambda w, b: (xb @ w.T + b).sum(), layer.w, layer.b)

# T12: 1-D input path
x1 = Tensor(rng.normal(size=4))
numeric_grad(lambda w, b: (x1 @ w.T + b).sum(), layer.w, layer.b)

# T13: shape sanity — batch of 5, out_features 3
assert layer(Tensor(rng.normal(size=(5, 4)))).data.shape == (5, 3)

# T12b: gradient check with the 1-D operand on the RIGHT
xw = Tensor(rng.normal(size=(3, 4)), requires_grad=True)   # A: (3,4)
v  = Tensor(rng.normal(size=4), requires_grad=True)        # v: (4,)
numeric_grad(lambda a, b: (a @ b).sum(), xw, v)

print("successfully")