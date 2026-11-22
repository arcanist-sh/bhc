-- Map and Set functions partially applied or passed as values, at String
-- and Text keys. The generic wrapper closure compared the keys by address:
-- every word became a key of its own, and lookups found nothing.
import qualified Data.Map.Strict as M
import qualified Data.Set as S
import qualified Data.Text as T

wordFreq :: String -> M.Map String Int
wordFreq = foldr (\w -> M.insertWith (+) w 1) M.empty . words

main :: IO ()
main = do
  let m = wordFreq "a b a c b a"
  print (M.toList m)
  print (M.lookup "a" m, M.findWithDefault 0 "z" m, M.member "c" m)
  print (M.foldrWithKey (\k v acc -> k ++ show v ++ acc) "" m)
  print (M.toList (M.filter (> 1) m), M.keys m, M.elems (M.map (* 10) m))
  print (M.toList (M.unionWith (+) m (M.fromList [("a", 10), ("d", 1)])))
  print (S.toList (foldr S.insert S.empty (words "b a b c a")))
  print (S.toList (foldr (\w -> S.insert w) S.empty ["x", "y", "x"]))
  print (map (M.lookup "a") [m], map (M.findWithDefault 0 "b") [m])
  print (map (flip M.lookup m) ["a", "z"], map (M.toList . M.delete "a") [m])
  let f = M.insert "a" 2 in print (M.toList (f (M.fromList [("a", 1), ("b", 1)])))
  print (M.toList (foldr (\w -> M.insertWith (+) (T.pack w) (1 :: Int)) M.empty (words "t u t")))
  print (M.toList (foldr (\k -> M.insertWith (+) k 1) M.empty [3, 1, 3 :: Int]))
