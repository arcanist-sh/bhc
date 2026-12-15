import qualified Data.IntMap as IM

m :: IM.IntMap String
m = IM.fromList [(3,"c"),(1,"a"),(2,"b"),(5,"e")]

main :: IO ()
main = do
  print (IM.toList (IM.fromListWith (++) [(1,"a"),(1,"b"),(2,"c")]))
  print (IM.alter (fmap (++ "?")) 3 m, IM.alter (const (Just "new")) 9 m)
  print (IM.foldrWithKey (\k v a -> show k ++ v ++ a) "" m)
  print (IM.unions [m, IM.singleton 9 "z"], IM.notMember 4 m)
  print (IM.filterWithKey (\k _ -> odd k) m, IM.mapMaybe (\v -> if v == "b" then Nothing else Just (v ++ v)) m)
  print (IM.toDescList m, IM.intersectionWith (++) m m)
  print (IM.differenceWith (\a b -> if a == "a" then Nothing else Just (a ++ b)) m m)
  print (IM.insertWithKey (\k a b -> show k ++ a ++ b) 1 "n" m)
  print (IM.adjustWithKey (\k v -> show k ++ v) 2 m, IM.updateLookupWithKey (\_ _ -> Nothing) 1 m)
  print (IM.lookupMin m, IM.lookupMax m, IM.findMin m, IM.findMax m)
  print (IM.deleteMin m, IM.deleteMax m, IM.minView m, IM.maxViewWithKey m)
  print (IM.partition (== "a") m, IM.partitionWithKey (\k _ -> k > 2) m)
  print (IM.lookupLT 3 m, IM.lookupGE 4 m, IM.lookupGT 5 m, IM.lookupLE 0 m)
  print (IM.split 2 m, IM.splitLookup 3 m)
  print (IM.mapEither (\v -> if v < "c" then Left v else Right (length v)) m)
  print (IM.mapAccum (\a v -> (a ++ v, length v)) "" m, IM.mapAccumWithKey (\a k v -> (a + k, v)) 0 m)
  print (IM.fromListWithKey (\k a b -> show k ++ a ++ b) [(1,"a"),(1,"b")], IM.unionsWith (++) [m, m])
  print (IM.mapMaybeWithKey (\k v -> if k == 2 then Nothing else Just v) m, IM.insertLookupWithKey (\_ a b -> a ++ b) 1 "x" m)
