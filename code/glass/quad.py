import numpy as np
def quad(c,n,u0,u1,z0,z1):
    """rectangle on the vertical plane through c with normal n: u along cross(z,n), z absolute height"""
    c=np.array(c,float); n=np.array(n,float); n[2]=0; n/=np.linalg.norm(n); es=np.cross([0,0,1],n); es/=np.linalg.norm(es)
    b=lambda u,z: (c+es*u)[:2].tolist()+[z]
    return [[round(v,3) for v in b(u0,z0)],[round(v,3) for v in b(u1,z0)],[round(v,3) for v in b(u1,z1)],[round(v,3) for v in b(u0,z1)]]
