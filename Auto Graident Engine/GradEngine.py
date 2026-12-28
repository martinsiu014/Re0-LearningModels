import numpy as np

print("Autograd module loaded successfully.")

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


class Tensor:

    def __init__(self, data, requires_grad=False, _children=()): #children is initalized as an empty set

        self.data = np.asarray(data,np.float64) #shallow copy of the array

        self.requires_grad = requires_grad

        self.grad = np.zeros_like(self.data) #zeros_like vs zeros(data.shape): zeros_like will inherit the dtype of data

        self._prev = set(_children)

        self._backward = lambda: None #backward is an empty anynomus function as default,equal to def fn(): -> None




    def __add__(self,other):

        other = other if isinstance(other, Tensor) else Tensor(other) #check and ensure same dtype

        out = Tensor(self.data + other.data , _children=(self,other)) #adding



        def backward():

            self.grad += unbroadcasting(out.grad,self.data.shape)

            other.grad += unbroadcasting(out.grad,other.data.shape)



        out._backward = backward
        return out



    def __mul__(self, other):

        other = other if isinstance(other, Tensor) else Tensor(other)

        out = Tensor(self.data*other.data , _children=(self,other))



        def backward(): #Careful to chain rule

            self.grad += unbroadcasting(out.grad*other.data,self.data.shape) # math deduced:∂(self.data)/∂(The most forward element := L) = other.data

            other.grad += unbroadcasting(out.grad*self.data,other.data.shape) # ∂(other.data)/∂(The most forward element := L) = self.data

                                                # ,where L = self.data*other.data

        out._backward = backward
        return out

    def __pow__(self,n):

        if isinstance(n, (int,float)):
            out = Tensor(self.data**n , _children=(self,))
        else:
            raise TypeError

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
        out = Tensor(self.data @ other.data , _children=(self,other)) #(self,other) = (A,B)

        def _backward():
            self.grad += unbroadcasting(out.grad @ np.swapaxes(other.data,-1,-2),self.data.shape)
            other.grad += unbroadcasting(np.swapaxes(self.data,-1,-2) @ out.grad,other.data.shape)


        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data)  , _children=(self,))

        def _backward():
            self.grad += out.grad*out.data

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data),_children=(self,))

        def _backward():
            self.grad += out.grad*(self.data**-1)

        out._backward = _backward
        return out

    def max(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(np.maximum(self.data,other.data),_children=(self,other))

        def _backward():
             
            equal = (self.data==other.data)
            mask_self = (self.data>other.data) + 0.5*equal
            mask_other = (other.data>self.data) + 0.5*equal

            self.grad += unbroadcasting(out.grad*mask_self,self.data.shape)
            other.grad += unbroadcasting(out.grad*mask_other,other.data.shape)
        out._backward = _backward
        return out


    def sum(self, axis=None, keepdims=False):
        out = Tensor( self.data.sum(axis=axis, keepdims=keepdims) , _children=(self,))

        def _backward():
            if (axis is not None) and (not keepdims):
                out.grad = np.expand_dims(out.grad,axis=axis) # expand dim (n,) back to (1,n) to prevent invalid gradient as (n,) will be broadcasted into (n,1)
            self.grad += out.grad

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        reduced = self.data.sum(axis=axis, keepdims=keepdims)
        count = self.data.size/reduced.size
        out = Tensor(  reduced/count, _children=(self,))


        def _backward():
            if (axis is not None) and (not keepdims):
                    out.grad = np.expand_dims(out.grad,axis=axis) # expand dim (n,) back to (1,n) to prevent invalid gradient as (n,) will be broadcasted into (n,1)
            self.grad += out.grad/count

        out._backward = _backward
        return out

    def reshape(self,*shape):
        if len(shape) ==1 and isinstance(shape[0],(tuple,list)):
            shape = shape[0]

        out = Tensor(  self.data.reshape(shape) , _children=(self,))

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def transpose(self,*axes):
        if  len(axes) == 0 or (len(axes)==1 and axes[0] is None): #handle axis is None case
            axes = None
        elif len(axes) == 1 and isinstance(axes[0],(tuple,list)): #support both tuple and list
            axes = tuple(axes[0])

        inv_axes = None if axes is None else tuple(np.argsort([i % self.data.ndim for i in axes])) # e.g. -1%3 = 2 (nomralize neg values)
                                                                                                   #Invert axis permutation for backward
        out = Tensor(np.transpose(self.data,axes), _children=(self,))

        def _backward():

            self.grad += np.transpose(out.grad,inv_axes)

        out._backward = _backward
        return out

    @property
    def T(self):
        return self.transpose()


    def __getitem__(self,idx):
        out_data = self.data[idx]
        out = Tensor(out_data, _children=(self,))

        def _backward():
            np.add.at(self.grad,idx,out.grad)

        out._backward = _backward
        return out






        



    def backward(self)-> None:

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
        self.grad = np.zeros_like(self.data)
            

#AI test sets
# Test 2a: Leading-dim broadcast (2, 3) + (3,)
a = Tensor([[1., 2., 3.], [4., 5., 6.]])
b = Tensor([10., 20., 30.])
c = a + b
c.backward()
assert np.allclose(a.grad, np.ones((2, 3)))
assert np.allclose(b.grad, [2., 2., 2.]) and b.grad.shape == (3,)

# Test 2b: Size-1 stretched dims (2, 1) * (1, 3)
x = Tensor([[1.], [2.]])
y = Tensor([[10., 20., 30.]])
z = x * y
z.backward()
assert np.allclose(x.grad, [[60.], [60.]]) and x.grad.shape == (2, 1)
assert np.allclose(y.grad, [[3., 3., 3.]]) and y.grad.shape == (1, 3)

# Test 2c: Scalar () * 2D (2, 2)
s = Tensor(5.0)
m = Tensor([[1., 2.], [3., 4.]])
out = m * s
out.backward()
assert np.allclose(s.grad, 10.0) and s.grad.shape == ()
assert np.allclose(m.grad, [[5., 5.], [5., 5.]])

print("Stage 2 passed!")



a = Tensor([[1.0, -2.0, 3.0],
            [0.5,  2.0, -1.0]])
b = Tensor([0.5, -1.0, 2.0])

numeric_grad(lambda a, b: ((a + b) ** 3) / (a * a + 1.0) - 2.0 * b, a, b)
numeric_grad(lambda a, b: 10.0 - 2.0 / (a * a + 1.0) - b, a, b)

print("stage3 passed")


rng = np.random.default_rng(42)

# 1. 2D matmul
A = Tensor(rng.normal(size=(3, 4)))
B = Tensor(rng.normal(size=(4, 2)))
numeric_grad(lambda A, B: A @ B, A, B)

# 2. Batched 3D matmul with broadcasting: (2, 3, 4) @ (4, 5)
A3 = Tensor(rng.normal(size=(2, 3, 4)))
B2 = Tensor(rng.normal(size=(4, 5)))
numeric_grad(lambda A, B: A @ B, A3, B2)

# 3. Square-matrix sum trap (non-uniform weights catch wrong-axis broadcast!)
X = Tensor(rng.normal(size=(3, 3)))
w = Tensor([1.0, 2.0, 3.0])
numeric_grad(lambda X: X.sum(axis=1, keepdims=False) * w, X)
numeric_grad(lambda X: X.sum(axis=0, keepdims=True) * w, X)

# 4. Multi-axis mean on 3D tensor
X3 = Tensor(rng.normal(size=(2, 3, 4)))
w3 = Tensor([1.0, -2.0, 3.0])
numeric_grad(lambda X: X.mean(axis=(0, 2), keepdims=False) * w3, X3)
numeric_grad(lambda X: X.mean(), X3)

print("stage4 passed")

rng = np.random.default_rng(42)

# 1. reshape: inferred -1 + two differently-reshaped branches accumulating into same x
x = Tensor(rng.normal(size=(2, 3, 4)))
w1 = Tensor(rng.normal(size=(2, 12)))
w2 = Tensor(rng.normal(size=(24,)))
numeric_grad(lambda x: (x.reshape(2, -1) * w1).sum() + (x.reshape(-1) * w2).sum(), x)
print("PASS: reshape multi-branch + -1")

# 2. transpose: 3-cycle (NOT self-inverse!)
x = Tensor(rng.normal(size=(2, 3, 4)))
w_perm = Tensor(rng.normal(size=(3, 4, 2)))
numeric_grad(lambda x: (x.transpose(1, 2, 0) * w_perm).sum(), x)
print("PASS: transpose 3-cycle")

# 3. transpose: negative axes equivalent to (1, 2, 0)
numeric_grad(lambda x: (x.transpose(-2, -1, 0) * w_perm).sum(), x)
print("PASS: transpose negative axes")

# 4. .T on 3D tensor
w_T = Tensor(rng.normal(size=(4, 3, 2)))
numeric_grad(lambda x: (x.T * w_T).sum(), x)
print("PASS: 3D .T")

# 5. __getitem__: duplicate fancy indices (embedding lookup pattern)
x = Tensor(rng.normal(size=(4, 3)))
idx = [0, 0, 2, 0, 1]
w_emb = Tensor(rng.normal(size=(5, 3)))
numeric_grad(lambda x: (x[idx] * w_emb).sum(), x)
print("PASS: getitem duplicate fancy idx")

# 6. __getitem__: 2D paired fancy indexing with duplicates
x = Tensor(rng.normal(size=(3, 4)))
w_pair = Tensor(rng.normal(size=(3,)))
numeric_grad(lambda x: (x[[0, 0, 1], [1, 1, 2]] * w_pair).sum(), x)
print("PASS: getitem 2D paired duplicates")

# 7. __getitem__: reversed & strided slice
x = Tensor(rng.normal(size=(4, 5)))
w_slice = Tensor(rng.normal(size=(4, 2)))
numeric_grad(lambda x: (x[::-1, 1::2] * w_slice).sum(), x)
print("PASS: getitem strided/reversed slice")

# 8. __getitem__: boolean mask (fixed outside fn so perturbations don't flip the mask)
x = Tensor(rng.normal(size=(3, 4)))
mask = x.data > 0
w_mask = Tensor(rng.normal(size=(int(mask.sum()),)))
numeric_grad(lambda x: (x[mask] * w_mask).sum(), x)
print("PASS: getitem boolean mask")

# 9. __getitem__: 0-D scalar extraction overlapping with a slice
x = Tensor(rng.normal(size=(3, 4)))
w_row = Tensor(rng.normal(size=(4,)))
numeric_grad(lambda x: x[1, 2] * 3.0 + (x[1, :] * w_row).sum(), x)
print("PASS: getitem scalar + overlapping slice")

rng = np.random.default_rng(42)
w = Tensor(rng.normal(size=(2, 3)))

# 1. exp & log
x_pos = Tensor(rng.uniform(0.5, 3.0, size=(2, 3)))
numeric_grad(lambda x: (x.exp() * w).sum(), x_pos)
numeric_grad(lambda x: (x.log() * w).sum(), x_pos)
print("PASS: exp & log")

# 2. max: broadcasting + exact ties (a[0,1]==b[1] and a[1,1]==b[1])
a = Tensor([[1.0, 2.0, 3.0],
            [4.0, 2.0, 1.0]])
b = Tensor([2.0, 2.0, 2.0])
numeric_grad(lambda a, b: (a.max(b) * w).sum(), a, b)
print("PASS: max broadcasting + ties")

# 3. max with scalar 0.0 (ReLU pattern, including exact 0.0)
x_zero = Tensor([[-2.0, 0.0, 1.5],
                 [ 0.5, -1.0, 3.0]])
numeric_grad(lambda x: (x.max(0.0) * w).sum(), x_zero)
print("PASS: max with scalar")

# 4. max with self (catches any tie double-counting!)
numeric_grad(lambda x: (x.max(x) * w).sum(), x_pos)
print("PASS: max(x, x)")

