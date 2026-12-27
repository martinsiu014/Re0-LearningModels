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


class Tensor:

    def __init__(self, data, requires_grad=False, _childern=()): #children is initalized as an empty set

        self.data = np.asarray(data,np.float64) #shallow copy of the array

        self.requires_grad = requires_grad

        self.grad = np.zeros_like(self.data) #zeros_like vs zeros(data.shape): zeros_like will inherit the dtype of data

        self._prev = set(_childern)

        self._backward = lambda: None #backward is an empty anynomus function as default,equal to def fn(): -> None



    def __add__(self,other):

        other = other if isinstance(other, Tensor) else Tensor(other) #check and ensure same dtype

        out = Tensor(self.data + other.data , _childern=(self,other)) #adding



        def backward():

            self.grad += unbroadcasting(out.grad,self.data.shape)

            other.grad += unbroadcasting(out.grad,other.data.shape)



        out._backward = backward
        return out



    def __mul__(self, other):

        other = other if isinstance(other, Tensor) else Tensor(other)

        out = Tensor(self.data*other.data , _childern=(self,other))



        def backward(): #Careful to chain rule

            self.grad += unbroadcasting(out.grad*other.data,self.data.shape) # math deduced:∂(self.data)/∂(The most forward element := L) = other.data

            other.grad += unbroadcasting(out.grad*self.data,other.data.shape) # ∂(other.data)/∂(The most forward element := L) = self.data

                                                # ,where L = self.data*other.data

        out._backward = backward
        return out

    def __pow__(self,n):

        if isinstance(n, (int,float)):
            out = Tensor(self.data**n , _childern=(self,))
        else:
            raise TypeError

        def backward():
            self.grad += (n*(self.data**(n-1))*out.grad) #chain rule again!


        out._backward = backward
        return out

    def __neg__(self):
        return self*-1

    def __sub__(self,other):
        return self +(-other)

    def __truediv__(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other**-1)

    def __radd__(self,other):
        return self + other
    def __rsub__(self,other):
        return self + (-other)
    def __rmul__(self, other):
        return self*other
    def __rtruediv__(self,other):
        return self * (other**-1)

    def __matmul__(self,other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data , _childern=(self,other)) #(self,other) = (A,B)

        def _backward():
            self.grad += unbroadcasting(out.grad @ np.swapaxes(other.data,-1,-2),self.data.shape)
            other.grad += unbroadcasting(np.swapaxes(self.data,-1,-2) @ out.grad,other.data.shape)


        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor( self.data.sum(axis=axis, keepdims=keepdims) , _childern=(self,))

        def _backward():
            if (axis is not None) and (not keepdims):
                out.grad = np.expand_dims(out.grad,axis=axis) # expand dim (n,) back to (1,n) to prevent invalid gradient as (n,) will be broadcasted into (n,1)
                self.grad += unbroadcasting(out.grad, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        reduced = self.data.sum(axis=axis, keepdims=keepdims)
        count = self.data.size/reduced.size
        out = Tensor(  reduced/count, _childern=(self,))


        def _backward():
            if (axis is not None) and (not keepdims):
                    out.grad = np.expand_dims(out.grad,axis=axis) # expand dim (n,) back to (1,n) to prevent invalid gradient as (n,) will be broadcasted into (n,1)
                    self.grad += unbroadcasting(out.grad/count, self.data.shape)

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