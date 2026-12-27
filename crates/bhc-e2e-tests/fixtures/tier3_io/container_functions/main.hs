module Main where
import qualified Data.Map as M
import qualified Data.Map.Strict as MS
import qualified Data.IntMap as I
import qualified Data.IntMap.Strict as IS
import qualified Data.Set as S
import qualified Data.IntSet as IS'
import Data.Functor.Identity
main :: IO ()
main = do
  let m = M.fromList (zip "abcde" [1 :: Int ..]); n = M.fromList (zip "cdefg" [10 :: Int ..])
  print (m M.!? 'a', m M.!? 'z', M.disjoint m n, M.compose (M.fromList [(1, 'x'), (3, 'y')]) m)
  print (M.alterF (\v -> [Nothing, fmap (+ 1) v, Just 0]) 'a' m)
  print (M.deleteFindMin m, M.deleteFindMax m, M.updateMin (const Nothing) m, M.updateMax (Just . negate) m)
  print (M.differenceWithKey (\k a b -> if k == 'c' then Nothing else Just (a * b)) m n, M.intersectionWithKey (\k a b -> (k, a, b)) m n)
  print (M.foldl' (-) 0 m, M.foldrWithKey' (\k a b -> (k, a) : b) [] m, M.fromAscList [(1,'a'),(1,'b'),(2,'c')], M.fromAscListWith (++) [(1,"a"),(1,"b"),(2,"c")])
  print (M.fromDescList [(3,'a'),(2,'b'),(2,'c')], M.fromDescListWith (++) [(3,"a"),(2,"b"),(2,"c")], M.fromDistinctAscList [(1,'a'),(2,'b')], M.fromDistinctDescList [(2,'a'),(1,'b')])
  print (M.isSubmapOfBy (<) m m, M.isProperSubmapOf m m, M.isProperSubmapOf (M.delete 'a' m) m)
  print (M.mapAccumRWithKey (\a k b -> (a ++ [k], b + length a)) [] m, M.mapEitherWithKey (\_ a -> if even a then Left a else Right (show a)) m)
  print (M.mapKeysMonotonic succ m, M.mergeWithKey (\_ a b -> Just (a + b)) id (const M.empty) m n, MS.mapMaybe (\a -> if a > 2 then Just (a * 2) else Nothing) m)
  print (runIdentity (M.traverseWithKey (\k a -> Identity (k, a)) m), M.traverseWithKey (\_ a -> if a > 0 then Just (a + 1) else Nothing) m, M.traverseMaybeWithKey (\_ a -> Just (if odd a then Just a else Nothing)) m)
  _ <- M.traverseWithKey (\k a -> print (k, a)) m
  print (M.updateAt (\_ _ -> Nothing) 1 m, M.updateWithKey (\k a -> if k == 'b' then Just (a * 9) else Nothing) 'b' m, M.valid m, M.unions (M.splitRoot m) == m)
  let i = I.fromList (zip [5, 3, -2, 8] "wxyz")
  print (i I.!? 3, i IS.! 5, I.assocs i, I.keysSet i, I.fromSet (* 2) (IS'.fromList [3, 1]), I.restrictKeys i (IS'.fromList [3, 5]), I.withoutKeys i (IS'.fromList [3, 5]))
  print (I.foldMapWithKey (\k a -> [(k, a)]) i, I.foldl (flip (:)) [] i, I.foldr' (:) [] i, I.mapKeys (* 2) i, I.mapKeysWith (\a _ -> a) (`div` 4) i)
  print (I.alterF (\v -> (v, Just 'q')) 3 i, I.update (const Nothing) 3 i, I.updateMin (const Nothing) i, I.spanAntitone (< 4) i, I.traverseWithKey (\k a -> [(k, a)]) i)
  print (I.mapEitherWithKey (\k a -> if k > 3 then Left a else Right k) i, I.deleteFindMin i, I.isSubmapOf i i, I.disjoint i I.empty)
  let s = S.fromList "hello"; t = IS'.fromList [5, -3, 9, 2]
  print (S.deleteFindMin s, S.deleteFindMax s, S.powerSet (S.fromList [1 :: Int, 2, 3]), S.disjointUnion s (S.fromList [1 :: Int]), S.foldr' (:) [] s, S.alterF (\b -> [b, not b]) 'x' s)
  print (S.fromDescList "zyyx", S.fromDistinctDescList "zyx", S.valid s)
  print (IS'.minView t, IS'.maxView t, IS'.findMin t, IS'.findMax t, IS'.deleteMin t, IS'.deleteMax t, IS'.elems t, IS'.toDescList t, IS'.notMember 5 t)
  print (IS'.map (`div` 2) t, IS'.partition even t, IS'.split 2 t, IS'.splitMember 2 t, IS'.lookupLT 2 t, IS'.lookupGE 3 t, IS'.lookupLE 1 t, IS'.lookupGT 9 t)
  print (IS'.unions [t, IS'.fromList [1]], IS'.disjoint t t, IS'.isProperSubsetOf t t, IS'.spanAntitone (< 3) t)
