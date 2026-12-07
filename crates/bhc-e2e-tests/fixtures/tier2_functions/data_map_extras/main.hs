-- Data.Map's min/max, views, partition, elemAt, restrictKeys/withoutKeys,
-- unionsWith and lookupLT/GT/LE/GE (out of scope or stubs), and
-- toDescList (it was ascending), for Map and Set.
import Data.Map (Map, findMax, lookupMin)
import qualified Data.Map as M
import qualified Data.Map.Strict as MS
import qualified Data.Set as S

main :: IO ()
main = do
  let m = M.fromList [(i, show (i * i)) | i <- [1 .. 5 :: Int]]
      e = M.empty :: Map Int String
  print (lookupMin m, M.lookupMax m, lookupMin e)
  print (M.findMin m, findMax m)
  print (M.deleteMin m)
  print (M.deleteMax m)
  print (M.minViewWithKey m)
  print (M.maxViewWithKey e)
  print (M.minView m, M.maxView m)
  print (M.partition ((> 1) . length) m)
  print (M.foldr' (\v acc -> v ++ acc) "" m)
  print (M.elemAt 2 m)
  print (M.restrictKeys m (S.fromList [2, 4, 9]))
  print (M.withoutKeys m (S.fromList [1, 2]))
  print (M.unionsWith (++) [m, M.fromList [(1, "x"), (7, "y")]])
  print (M.lookupLT 3 m, M.lookupGT 3 m, M.lookupLE 3 m, M.lookupGE 6 m)
  print (M.lookupLT 1 m, M.lookupGE 0 m)
  let w = MS.fromList [("b", 2.5 :: Double), ("a", 1.0)]
  print (MS.lookupMin w, MS.findMax w, MS.lookupLE "az" w)
  case M.minViewWithKey w of
    Just ((k, v), rest) -> putStrLn (k ++ " " ++ show v ++ " " ++ show (M.size rest))
    Nothing -> putStrLn "empty"
  print (M.toDescList m)
  print (S.toDescList (S.fromList "hello"))
