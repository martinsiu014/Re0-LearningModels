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
                if self.requires_grad:
                    self.grad += unbroadcasting(out.grad @ np.swapaxes(other.data,-1,-2),self.data.shape)
                if other.requires_grad:
                    other.grad += unbroadcasting(np.swapaxes(self.data,-1,-2) @ out.grad,other.data.shape)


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
            
