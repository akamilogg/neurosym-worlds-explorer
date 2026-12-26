from colony_world.tools.conceptlm_k_auto_fit import split,votes

def test_auto_disjoint_fit_and_check():
    groups=[dict(words=[3,4,5,6],text=list('abcd'))]
    rows=[dict(i=i,g=0,check=int(i>=8),js=[[1,1,int(k!=int(i>=6))] for k in range(3)])
          for i in range(12)]
    roles,d=split(groups,rows,[0,0,0,1,1,1,1])
    assert d[0]['accepted'] and d[0]['check']==[0,4,0]
    assert roles['R'][3]==roles['R'][4]!=roles['R'][5]==roles['R'][6]
    assert roles['S'][3]!=roles['S'][4]
    rows[0]['js']=rows[9]['js']
    assert not split(groups,rows,[0,0,0,1,1,1,1])[1][0]['accepted']
    assert votes([[[0,0,0]]*3]).sum()==0
