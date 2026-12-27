module Main where
import qualified Data.Map as M
import qualified Data.Set as S
f1 :: Ord k => k -> M.Map k a -> Maybe a
f1 k m = M.lookup k m
f2 :: Ord k => k -> a -> M.Map k a -> M.Map k a
f2 k v m = M.insert k v m
f3 :: Ord k => k -> M.Map k a -> M.Map k a
f3 k m = M.delete k m
f4 :: Ord k => [(k, a)] -> M.Map k a
f4 = M.fromList
f5 :: Ord k => k -> M.Map k a -> Bool
f5 k m = M.member k m
f6 :: Ord k => k -> S.Set k -> Bool
f6 k m = S.member k m
f7 :: Ord k => k -> S.Set k -> S.Set k
f7 k m = S.insert k m
f8 :: Ord k => (a -> a) -> k -> M.Map k a -> M.Map k a
f8 f k m = M.adjust f k m
f9 :: Ord k => (Maybe a -> Maybe a) -> k -> M.Map k a -> M.Map k a
f9 f k m = M.alter f k m
main :: IO ()
main = do
  let m = M.fromList (zip ["b", "c"] [1 :: Int ..]); s = S.fromList ["b", "c"]
  print (f1 "b" m)
  print (f2 "b" 7 m)
  print (f2 "a" 7 m)
  print (f3 "b" m)
  print (f4 [("b", 1), ("a", 2), ("b", 3 :: Int)])
  print (f5 "b" m)
  print (f6 "b" s)
  print (f7 "b" s, f7 "a" s)
  print (f8 (+ 1) "b" m)
  print (f9 (fmap (+ 1)) "b" m)
