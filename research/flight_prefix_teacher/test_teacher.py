import numpy as np
from research.flight_prefix_teacher.study import design,ridge


def test_release_teacher_cannot_read_prefix_and_late_clock_is_aligned():
    p=np.column_stack([np.arange(6.),np.zeros(6)]);rel=np.zeros_like(p);sg=np.ones(6);h=np.array([6]);frame=np.arange(1,7);tr=np.zeros(6,int);start=np.zeros(1,int);pa=np.array([[1.,-1.]]);pb=np.array([[3.,2.]]);args=(p,rel,sg,h,frame,start,tr)
    a=design(*args,pa,pb,False);b=design(*args,pa*100,pb*100,False);np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a[5,-2:],[2,0]);priv=design(*args,pa,pb,True);np.testing.assert_allclose(priv[5,-3:-1],[.4,.6]);np.testing.assert_array_equal(priv[:,:a.shape[1]],a)


def test_ridge_held_rows_do_not_center_fitting_data():
    x=np.array([[1.],[2.],[3.],[4.]]);y=np.c_[x,-x].reshape(4,2);q=np.array([[2.],[8.]]);pred=ridge(x,y,q);np.testing.assert_allclose(pred[0],ridge(x,y,q[:1])[0]);np.testing.assert_allclose(pred[:,0],-pred[:,1]);np.testing.assert_allclose(ridge(x,np.ones((4,2)),q),1)
