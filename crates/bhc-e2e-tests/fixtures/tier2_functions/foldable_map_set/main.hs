-- Foldable and Functor over Data.Map and Data.Set: the generic consumers
-- walked the tree as a list (crashes, `length m` counted words).
import Control.Monad (forM_)
import Data.Foldable (toList)
import qualified Data.Map as M
import qualified Data.Set as S

main :: IO ()
main = do
  let m = M.fromList [(i, i * i) | i <- [1 .. 4 :: Int]]
      s = S.fromList [3, 1, 2 :: Int]
      w = M.fromList [("x", "ab"), ("y", "c")]
  mapM_ print m
  forM_ s print
  print (length m, sum m, product s, maximum m, minimum s)
  print (elem 9 m, notElem 9 m, any even s, all odd s, null m)
  print (toList m, toList s, foldr (:) [] m, foldl (-) 0 s)
  print (foldr (++) "" w, foldMap id w)
  print (fmap (+ 1) m, show <$> m)
  print (fmap length w)
