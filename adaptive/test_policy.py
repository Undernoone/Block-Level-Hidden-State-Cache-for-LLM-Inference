from policy import Policy
p=Policy()
keys=list(range(4))
assert p.decide(keys,[],False)==(False,set())
assert p.decide(keys,[0,1],False)==(False,{2,3})
assert p.decide(keys,[0,1,2],False)==(True,{3})
assert not p.decide(keys,[0,1,2],True)[0]
assert p.decide(keys,keys,True)[0]
assert not p.decide(list(range(9)),list(range(9)),True)[0]
p.decide(list(range(600)),[],False)
assert len(p.seen)==512
print('PASS')
