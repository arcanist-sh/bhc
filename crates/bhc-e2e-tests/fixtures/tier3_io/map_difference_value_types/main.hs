module Main where

import qualified Data.IntMap as IM
import qualified Data.Map as M
import qualified Data.Map.Strict as MS

ages :: M.Map String Int
ages = M.fromList [("ann", 30), ("bob", 41), ("cy", 7)]

names :: M.Map String String
names = M.fromList [("ann", "Ann"), ("cy", "Cy"), ("dee", "Dee")]

without :: Ord k => M.Map k a -> M.Map k b -> M.Map k a
without = M.difference

main :: IO ()
main = do
  print (M.difference ages names)
  print (ages M.\\ M.fromList [("bob", ())])
  print (M.intersection names ages)
  print (M.intersectionWith (\n s -> s ++ show n) ages names)
  print (MS.intersectionWith (,) names ages)
  print (without ages names)
  print (IM.difference (IM.fromList [(1, 'a'), (2, 'b')]) (IM.fromList [(2, True)]))
