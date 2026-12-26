import numpy as np

print("Autograd module loaded successfully.")

def unbroadcasting(grad,target_shape):
    while grad.ndim > len(target_shape):
            grad = np.sum(grad,axis=0)
    for axis,size in enumerate(target_shape):
        if size == 1:
            grad = np.sum(grad,axis=axis,keepdims=True)
    return grad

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