# README #

### What is this repository for? ###

This is a python implementation of Anna Neufeld's paper's new approach to fixing the "double dipping" problem in doing DEG analysis on a test split between clusters that were defined using a training split. Make sure to cite them too even if you're using my python package!

Check out their paper here: https://arxiv.org/abs/2207.00554
And their R implementation here: https://anna-neufeld.github.io/countsplit/
I don't want anyone to give me undue credit for their idea =). They also have some great explainers over there on why it's so important to use this approach!

_One important difference_
One important difference between their original implementation, and ours here (other than R vs python 😉), is that ours is non-parametric, based on bootstrapped sampling. In essense, it takes a random sample of the observed counts data through a bootstrapped simulation of the data, rather than distributional thinning. Data thinning works by simulating counts that fit a negative binomial (or similar) distribution, matching the simulated parameters to the measured parameters, then subtract the difference of the simulation from the original observed matrix. Here, we make an bootstrapped simulation, so that you don't need to assume a Negative Binomial, Poisson, or any other kind of distribution. As long as it's count data, it works & will preserve the original distributions. If we're thinking of the classic bag of marbles example, we simulate the whole bag of marbles with each count as its own object, dump out half (or whatever fraction), into sub-bag-1 and sub-bag-2, for a 2 way split. Then it recollates and gets you your final matrices.


### How do I get set up? ###

`python3 -m pip install count_split`

You can also install using the setup.py script in the distribution like so:
`python3 setup.py install`


### How do I run use this package? ###

This package assumes that the imput matrix is organized with samples in columns, and variables in rows.
For single-cell experiments, this is cells in columns and genes in rows. Make sure that this is the case, or transpose the matrix when calling the pertinent function
To keep memory use low, we do it peice-meal, breaking the columns into bins.
If you have memory issues, try decreaseing bin_size to something lower (default: bin_size=5000)

** If you've got a dense or sparse matrix:
* Note that if you're using scanpy/anndata, the hdf5 file will often have an "X" object, that is typically a sparse matrix. 

```python
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, lil_matrix
from count_split.count_split import multi_split
from matplotlib import pyplot as plt

in_mat = np.random.negative_binomial(.1, .1, size=(1000,5000))

mat1, mat2 = multi_split(in_mat, 
                percent_vect=[0.5, 0.5],
                bin_size = 5000)

# Now we'll just check out how correlated they are!
plt.scatter(np.log(1+mat1.flatten()),np.log(1+mat2.flatten()), s=2)
plt.show()
```
You can see that they are indeed correlated, but there's noise! This is the noise that simply comes from the random sampling of our observation of the underlying data. This is why it's so important not to overfit to the training data!
![correlation plot](assets/correlation.png)

```
## It also works for sparse matrices:
mat1, mat2 = multi_split(csc_matrix(in_mat), 
                percent_vect=[0.5, 0.5],
                bin_size = 5000)

mat1, mat2 = multi_split(csr_matrix(in_mat), 
                percent_vect=[0.5, 0.5],
                bin_size = 5000)

mat1, mat2 = multi_split(lil_matrix(in_mat), 
                percent_vect=[0.5, 0.5],
                bin_size = 5000)

```

## That means it works for scanpy/adata too!:
As mentioned above, if you're using the scanpy/adata formatting, you can get your split matrices by using the X key:
```python
train, val, test = multi_split(adata.X.T, percent_vect=[0.39, 0.26, 0.35])
```
*But note that we fed in the transpose!* This repo will count-split the columns. So if you have your cells in rows, you'll have to transpose it. (Look, alright, I started doing single cell stuff when we had only 100 cells to look at... I'm switching though, I'm switching...)

## If you're using the more generic hdf5 file format, and you have a dense matrix stored, you can split that too!
*but right now it only works for pairwise splits*, but all you would need to do to do 3, is peice meal it
** If you've got an hdf5 file with a dense matrix stored under a specified key (default key is "infile"), you can split that too
```
from count_split.count_split import split_mat_counts_h5
split_mat_counts_h5(in_mat_file, out_mat_file_1, out_mat_file_2, percent_1=0.5, bin_size=5000, key="infile")
```

### License ###
This package is available via the AGPLv3 license.

### Who do I talk to? ###

* Repo owner/admin: scottyler89+bitbucket@gmail.com
