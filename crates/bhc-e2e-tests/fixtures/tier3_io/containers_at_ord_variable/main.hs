module Main where
import qualified Data.Map as M
import qualified Data.Set as S
import qualified Data.Foldable as F
import qualified Data.List as L
import Data.Functor.Identity
del :: Ord k => k -> M.Map k a -> M.Map k a
del k m = M.delete k m
uni :: Ord k => M.Map k a -> M.Map k a -> M.Map k a
uni a b = M.union a b
sd :: Ord k => k -> S.Set k -> (S.Set k, S.Set k, S.Set k, Bool, Bool, Int)
sd k s = (S.delete k s, S.union s (S.singleton k), S.difference s (S.singleton k), S.member k s, S.notMember k s, S.size s)
ld :: Ord a => a -> [a] -> ([a], [a], [a], [a], Bool, Bool, Maybe Int)
ld k s = (L.delete k s, L.union s [k], L.intersect s [k], L.nub s, F.elem k s, L.notElem k s, L.elemIndex k s)
af :: (Functor f, Ord k) => (Maybe a -> f (Maybe a)) -> k -> M.Map k a -> f (M.Map k a)
af f k m = fmap (maybe (M.delete k m) (\v -> M.insert k v m)) (f (M.lookup k m))
main :: IO ()
main = do
  let m = M.fromList (zip ["a", "b"] [1 :: Int ..])
  print (del "a" m, uni m (M.fromList [("c", 3)]))
  print (sd "a" (S.fromList ["a", "b"]))
  print (ld "a" ["a", "b", "a"])
  print (af (\v -> [Nothing, fmap (+ 1) v, Just 0]) "a" m)
  print (runIdentity (af (Identity . fmap (* 5)) "b" m))
