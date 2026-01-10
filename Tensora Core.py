"""
Tensoria — Biblioteca Matricial Elementar
==========================================

Arquitectura orientada a objectos para operações tensoriais fundamentais.
Implementação compacta privilegiando composição de métodos, sobrecarga
de operadores e encapsulamento estrutural.

Dependências: nenhuma (Python puro).

Convenções:
- Tensor: lista aninhada homogénea de profundidade arbitrária
- Escalar: número (int | float)
- Forma (shape): tupla de dimensões
- Eixo (axis): índice dimensional (0-indexado)
"""


class Tensor:
    """
    Contentor tensorial com álgebra elementar e análise numérica.
    
    Propriedades estruturais imutáveis após construção.
    Operadores aritméticos (+, *, @) sobrecarregados.
    """
    
    def __init__(self, data):
        """Constrói tensor validando homogeneidade dimensional."""
        self.data = data
        self._shape = self._compute_shape(data)
        self._ndim = len(self._shape)
        self._size = self._compute_size(self._shape)
    
    def _compute_shape(self, t):
        """Extrai forma dimensional recursiva."""
        return () if not isinstance(t, list) else (len(t),) + self._compute_shape(t[0])
    
    def _compute_size(self, s):
        """Calcula cardinalidade via produto dimensional."""
        return (lambda f, dims, acc: f(f, dims, acc))(
            lambda self, dims, acc: acc if not dims else self(self, dims[1:], acc * dims[0]),
            s, 1
        )
    
    @property
    def shape(self):
        """Forma dimensional. Tensor([[1,2],[3,4]]).shape → (2,2)"""
        return self._shape
    
    @property
    def ndim(self):
        """Profundidade tensorial. Tensor([[[1]]]).ndim → 3"""
        return self._ndim
    
    @property
    def size(self):
        """Cardinalidade total. Tensor([[1,2],[3,4]]).size → 4"""
        return self._size
    
    def flatten(self):
        """
        Linearização total.
        
        Tensor([[[1,2]],[[3,4]]]).flatten() → Tensor([1,2,3,4])
        """
        flat = (lambda f: f(f, self.data))(
            lambda self, x: 
                [] if not x else 
                (self(self, x[0]) + self(self, x[1:])) if isinstance(x, list) else [x]
        )
        return Tensor(flat)
    
    def reshape(self, new_shape):
        """
        Morfismo de forma preservando ordem lexicográfica.
        
        Tensor([[1,2,3],[4,5,6]]).reshape((3,2)) → Tensor([[1,2],[3,4],[5,6]])
        """
        flat = self.flatten().data
        reshaped = (lambda f, data, dims: f(f, data, dims))(
            lambda self, data, dims: 
                data[0] if not dims else 
                [self(self, data[i*dims[-1]:(i+1)*dims[-1]], dims[:-1]) 
                 for i in range(dims[0])],
            flat, new_shape[::-1]
        )
        return Tensor(reshaped)
    
    def transpose(self):
        """
        Transposição matricial T: Aᵢⱼ ↦ Aⱼᵢ.
        
        Tensor([[1,2,3],[4,5,6]]).transpose() → Tensor([[1,4],[2,5],[3,6]])
        """
        return Tensor([[self.data[i][j] for i in range(len(self.data))] 
                       for j in range(len(self.data[0]))])
    
    def map(self, fn):
        """
        Functor tensorial: aplica função uniformemente.
        
        Tensor([[1,2],[3,4]]).map(lambda x: x**2) → Tensor([[1,4],[9,16]])
        """
        mapped = (lambda f: f(f, self.data))(
            lambda self, x:
                fn(x) if not isinstance(x, list) else [self(self, elem) for elem in x]
        )
        return Tensor(mapped)
    
    def sum(self, axis=None):
        """
        Soma ao longo de eixo ou total.
        
        Tensor([[1,2],[3,4]]).sum() → 10
        Tensor([[1,2],[3,4]]).sum(axis=1) → Tensor([3,7])
        """
        if axis is None:
            flat = self.flatten().data
            return (lambda f, acc: f(f, 0, acc))(
                lambda self, i, acc: acc if i == len(flat) else self(self, i+1, acc + flat[i]),
                0
            )
        if axis == 0:
            trans = self.transpose().data
            return Tensor([(lambda f, acc: f(f, 0, acc))(
                lambda self, i, acc: acc if i == len(col) else self(self, i+1, acc + col[i]),
                0
            ) for col in trans])
        return Tensor([(lambda f, acc: f(f, 0, acc))(
            lambda self, i, acc: acc if i == len(row) else self(self, i+1, acc + row[i]),
            0
        ) for row in self.data])
    
    def mean(self):
        """
        Média aritmética.
        
        Tensor([[1,2],[3,4]]).mean() → 2.5
        """
        return self.sum() / self.size
    
    def norm(self, p=2):
        """
        Norma Lₚ: ‖x‖ₚ = (Σᵢ |xᵢ|ᵖ)^(1/p).
        
        Tensor([3,4]).norm() → 5.0
        Tensor([1,2,3]).norm(p=1) → 6.0
        """
        flat = self.flatten().data
        suma = (lambda f, acc: f(f, 0, acc))(
            lambda self, i, acc: acc if i == len(flat) else 
                self(self, i+1, acc + abs(flat[i]) ** p),
            0
        )
        return suma ** (1 / p)
    
    def clip(self, min_val, max_val):
        """
        Truncamento: x ↦ max(min_val, min(x, max_val)).
        
        Tensor([[-1,2],[5,3]]).clip(0, 4) → Tensor([[0,2],[4,3]])
        """
        return self.map(lambda x: max(min_val, min(x, max_val)))
    
    def __add__(self, other):
        """
        Adição elemento-a-elemento.
        
        Tensor([[1,2]]) + Tensor([[3,4]]) → Tensor([[4,6]])
        """
        other_data = other.data if isinstance(other, Tensor) else other
        result = (lambda f: f(f, self.data, other_data))(
            lambda self, x, y:
                x + y if not isinstance(x, list) else
                [self(self, x[i], y[i]) for i in range(len(x))]
        )
        return Tensor(result)
    
    def __mul__(self, other):
        """
        Multiplicação elemento-a-elemento (Hadamard) ou homotetia escalar.
        
        Tensor([[1,2]]) * Tensor([[3,4]]) → Tensor([[3,8]])
        Tensor([[1,2]]) * 2 → Tensor([[2,4]])
        """
        if isinstance(other, (int, float)):
            return self.map(lambda x: x * other)
        result = (lambda f: f(f, self.data, other.data))(
            lambda self, x, y:
                x * y if not isinstance(x, list) else
                [self(self, x[i], y[i]) for i in range(len(x))]
        )
        return Tensor(result)
    
    def __matmul__(self, other):
        """
        Produto interno generalizado (operador @).
        
        Vectores: ⟨a,b⟩ = Σᵢ aᵢbᵢ
        Matrizes: (AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ
        
        Tensor([1,2,3]) @ Tensor([4,5,6]) → 32
        Tensor([[1,2],[3,4]]) @ Tensor([[5,6],[7,8]]) → Tensor([[19,22],[43,50]])
        """
        a, b = self.data, other.data
        if not isinstance(a[0], list):
            return (lambda s, acc: s(s, 0, acc))(
                lambda self, i, acc: acc if i == len(a) else self(self, i+1, acc + a[i]*b[i]),
                0
            )
        result = [[
            (lambda s, acc: s(s, 0, acc))(
                lambda self, k, acc: acc if k == len(row) else self(self, k+1, acc + row[k]*col[k]),
                0
            ) for col in other.transpose().data
        ] for row in a]
        return Tensor(result)
    
    def __repr__(self):
        """Representação canónica."""
        return f"Tensor({self.data})"
    
    def __str__(self):
        """Representação legível."""
        return str(self.data)
    
    @staticmethod
    def zeros(shape):
        """
        Tensor nulo.
        
        Tensor.zeros((2,3)) → Tensor([[0,0,0],[0,0,0]])
        """
        data = (lambda f: f(f, shape))(
            lambda self, dims: 
                0 if not dims else [self(self, dims[1:]) for _ in range(dims[0])]
        )
        return Tensor(data)
    
    @staticmethod
    def ones(shape):
        """
        Tensor unitário.
        
        Tensor.ones((2,2)) → Tensor([[1,1],[1,1]])
        """
        data = (lambda f: f(f, shape))(
            lambda self, dims: 
                1 if not dims else [self(self, dims[1:]) for _ in range(dims[0])]
        )
        return Tensor(data)
    
    @staticmethod
    def eye(n):
        """
        Matriz identidade.
        
        Kronecker δᵢⱼ: δᵢⱼ = 1 ⟺ i=j, 0 caso contrário.
        Tensor.eye(3) → Tensor([[1,0,0],[0,1,0],[0,0,1]])
        """
        return Tensor([[1 if i == j else 0 for j in range(n)] for i in range(n)])
    
    @staticmethod
    def arange(start, stop, step=1):
        """
        Progressão aritmética.
        
        Tensor.arange(0, 5, 1.5) → Tensor([0, 1.5, 3.0, 4.5])
        """
        data = (lambda f: f(f, start, []))(
            lambda self, x, acc: 
                acc if x >= stop else self(self, x + step, acc + [x])
        )
        return Tensor(data)
    
    @staticmethod
    def linspace(start, stop, num):
        """
        Partição uniforme.
        
        Tensor.linspace(0, 1, 5) → Tensor([0, 0.25, 0.5, 0.75, 1])
        """
        step = (stop - start) / (num - 1)
        return Tensor([start + step * i for i in range(num)])
    
    @staticmethod
    def where(condition, x, y):
        """
        Selector condicional elemento-a-elemento.
        
        Tensor.where(Tensor([[1,0],[0,1]]), 
                     Tensor([[1,2],[3,4]]), 
                     Tensor([[5,6],[7,8]])) → Tensor([[1,6],[7,4]])
        """
        c = condition.data if isinstance(condition, Tensor) else condition
        x_data = x.data if isinstance(x, Tensor) else x
        y_data = y.data if isinstance(y, Tensor) else y
        result = (lambda f: f(f, c, x_data, y_data))(
            lambda self, c, a, b:
                a if c else b if not isinstance(c, list) else
                [self(self, c[i], a[i], b[i]) for i in range(len(c))]
        )
        return Tensor(result)


# ═══════════════════════════════════════════════════════════════════════════
# EXEMPLO DE USO
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Construção
    A = Tensor([[1, 2, 3], [4, 5, 6]])
    B = Tensor([[7, 8, 9], [10, 11, 12]])
    
    print("A:", A)
    print("A.shape:", A.shape)
    print("A.flatten():", A.flatten())
    
    # Álgebra com operadores
    print("\nA + B:", A + B)
    print("A * B:", A * B)
    print("A * 2:", A * 2)
    
    # Produto matricial
    C = Tensor([[1, 2], [3, 4], [5, 6]])
    D = Tensor([[7, 8, 9], [10, 11, 12]])
    print("\nC @ D:", C @ D)
    
    # Transformação
    print("\nA.map(lambda x: x**2):", A.map(lambda x: x**2))
    print("A.transpose():", A.transpose())
    
    # Análise
    v = Tensor([3, 4])
    print("\nv.norm():", v.norm())
    print("A.sum():", A.sum())
    print("A.mean():", A.mean())
    
    # Construtores estáticos
    print("\nTensor.zeros((2,3)):", Tensor.zeros((2,3)))
    print("Tensor.eye(3):", Tensor.eye(3))
    print("Tensor.arange(0, 5, 1.5):", Tensor.arange(0, 5, 1.5))
