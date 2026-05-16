import numpy as np

"""
    A suite of PCA operations on a numeric data matrix X (m "observations", or rows x n "features", or columns).
    Call recenter() first, then orthogonal_diagonalize(), before using the other methods.
    """

    #I will follow the convention outlined by the MATH2015 PCA lecture notes.

class PCA:
    def __init__(self, X, column_headers):
        self.X = X # data matrix: a NumPy array passed in from main, which gets it from DataUploader
        self.column_headers = column_headers  # list of column names from DataUploader

        self.B = None # recentered data matrix: B = X - column means (each column shifted so its mean = 0)
        self.S = None # sample covariance matrix: S = (B^T @ B) / (numrow - 1), shape (numcol x numcol)
        self.A = None # scaled matrix used for SVD: A = B / sqrt(numrow - 1), shape (numrow x numcol)
        self.P = None # rotation matrix P = V from SVD of A, shape (numcol x numcol); each column is a principal component direction
        self.Y = None # transformed (projected) data: Y = B @ P, shape (numrow x numcol)

        self.numrow = X.shape[0] # number of data points (rows)
        self.numcol = X.shape[1] # number of features (columns)

        self.col_means = None  # 1D array of length d: the mean of each column of X
        self.trace = None  # total variance = trace(S) = sum of eigenvalues
        self.eigenvalues = None  # 1D array of eigenvalues of S (variance explained per principal component)
        self.principal_components = None  # same as columns of P — the directions of maximum variance
        self.weights = None              # fraction of total variance explained by each principal component

    def recenter(self): #make B where bi = x,i - mu,i
        self.col_means = np.mean(self.X, axis=0)  # 1D array of length d: the mean value of each column
        self.B = self.X - self.col_means  # broadcasting: subtracts each column's mean from every row simultaneously
        """ Equivalent to saying: 
        self.B = np.zeros((self.numrow, self.numcol))
        for row in range(self.numrow):
            for col in range(self.numcol):
                self.B[row][col] = self.X[row][col] - self.col_means[col]
        """
        return self.B

    def compute_covariance(self):
        if self.B is None: # GUARDRAIL: recenter() must be called first
            raise ValueError("Call recenter() before computing the covariance matrix.")

        self.S = (self.B.T @ self.B) / (self.numrow - 1)  # B.T is (numcol x numrow); B.T @ B gives every pairwise dot product → (numcol x numcol)
        """ Equivalent: 
        self.S = np.zeros((self.numcol, self.numcol))
        for col_i in range(self.numcol):
            for col_j in range(self.numcol):
                total = 0.0
                for row in range(self.numrow):
                    total += self.B[row][col_i] * self.B[row][col_j]
                self.S[col_i][col_j] = total / (self.numrow - 1)
        """

        return self.S

    def diagonalize(self):
        if self.B is None: # GUARDRAIL: need B to build A
            raise ValueError("Call recenter() before diagonalize().")
        if self.S is None: # GUARDRAIL: need S to confirm eigenvalues later
            raise ValueError("Call compute_covariance() before diagonalize().")

        # 1: build A = B / sqrt(numrow - 1) 
        """Intuitive rescaling of B"""
        scaling_factor = np.sqrt(self.numrow - 1)
        self.A = self.B / scaling_factor  # broadcasting: divides every entry by the same scalar
        """
        self.A = np.zeros((self.numrow, self.numcol))
        for row in range(self.numrow):
            for col in range(self.numcol):
                self.A[row][col] = self.B[row][col] / scaling_factor
        """

        # 2: SVD of A → U (useless), singular_values, Vt  (A = U * diag(singular_values) * Vt)
        U_trash, singular_values_matrix, Vt = np.linalg.svd(self.A, full_matrices=False)

        # 3: P = V = Vt.T — each column of P is one principal component direction
        self.P = Vt.T
        self.principal_components = self.P

        # 4: eigenvalues of S = (singular values)^2 of A
        self.eigenvalues = singular_values_matrix ** 2  # vectorized: square sigma matrix (diagonal!)
        """
        self.eigenvalues = []
        for singular_value in singular_values_matrix:
            self.eigenvalues.append(singular_value ** 2)
        self.eigenvalues = np.array(self.eigenvalues)
        """
        
        return self.P

    def compute_trace(self):
        if self.S is None: #GUARDRAIL
            raise ValueError("Call compute_covariance() before compute_trace().")

        self.trace = np.trace(self.S) #Numpy vector operation: sum of diagonal entries of S = total variance
        return self.trace

    def compute_weights(self):
        if self.eigenvalues is None: #GUARDRAIL
            raise ValueError("Call diagonalize() before compute_weights().")
        if self.trace is None: #GUARDRAIL
            raise ValueError("Call compute_trace() before compute_weights().")

        self.weights = self.eigenvalues / self.trace  # vectorized: divides every eigenvalue by the same scalar
        """
        self.weights = []
        for lambda_value in self.eigenvalues:
            weight = lambda_value / self.trace
            self.weights.append(weight)
        self.weights = np.array(self.weights)
        """

        return self.weights
    
    #OPTIONAL: if we want to run PCA on correlation matrix instead of Covariance matrix

    def pca_correlation(self):
        if self.B is None: # GUARDRAIL
            raise ValueError("Call recenter() before pca_correlation().")

        # 1: compute the sample standard deviation of each col. of B
        col_stds = np.std(self.B, axis=0, ddof=1)  
        """Math Notes: axis=0 → one std per column; ddof=1 → divide by (n-1) for sample std dev"""

        # 2: divide every entry by its column's std dev → each column has mean 0 and std.dev 1
        self.B = self.B / col_stds  # broadcasting: divides each column by its own std dev simultaneously
        """
        standardized_B = np.zeros((self.numrow, self.numcol))
        for row in range(self.numrow):
            for col in range(self.numcol):
                standardized_B[row][col] = self.B[row][col] / col_stds[col]
        self.B = standardized_B
        """

        # 4: run the existing pipeline — self.S is now the correlation matrix
        self.compute_covariance()
        self.diagonalize()
        self.compute_trace()
        self.compute_weights()

    def transform(self):
        if self.B is None: # GUARDRAIL: need B (mean-centered, or standardized for correlation PCA)
            raise ValueError("Call recenter() before transform().")
        if self.P is None: # GUARDRAIL: need P from diagonalize()
            raise ValueError("Call diagonalize() before transform().")

        self.Y = self.B @ self.P  # matrix multiply: B (numrow x numcol) @ P^T (numcol x numcol) → Y (numrow x numcol)
        """ 
        self.Y = np.zeros((self.numrow, self.numcol))
        for row in range(self.numrow):
            for pc in range(self.numcol):
                total = 0.0
                for col in range(self.numcol):
                    total += self.B[row][col] * self.P[pc][col]
                self.Y[row][pc] = total
        """

        return self.Y