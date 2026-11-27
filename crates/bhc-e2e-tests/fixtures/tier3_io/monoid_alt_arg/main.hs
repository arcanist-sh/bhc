-- Data.Monoid's Alt (at Maybe and lists) and Data.Semigroup's Arg, as the
-- bundled modules give them (pandoc's ODT reader uses Alt); the monoids of
-- Ordering and the containers.
import Data.Monoid
import qualified Data.Semigroup as S
import qualified Data.IntMap as IM

main :: IO ()
main = do
  print (getAlt (Alt Nothing <> Alt (Just 3) <> Alt (Just (4 :: Int))))
  print (getAlt (mconcat [Alt [1], Alt [2, 3 :: Int]]))
  print (S.Arg (1 :: Int) "a" == S.Arg 1 "b", S.Arg (5 :: Int) "p" < S.Arg 7 "q")
  print (mempty :: Ordering, LT <> GT, EQ <> GT, mconcat [EQ, EQ, LT])
  print (IM.toList (IM.fromList [(1, "a")] <> IM.fromList [(2, "b")]), IM.null (mempty :: IM.IntMap Int))
