module Main where
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as C
import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.Lazy.Char8 as LC
import Data.Char (isDigit, toUpper, isSpace)
main :: IO ()
main = do
  let b = C.pack "hello world 42"; w = B.pack [1,2,3,2,1]
  print (C.words b, C.lines (C.pack "a\nb\n\nc"), C.unwords [b, b], C.unlines [b, b])
  print (C.takeWhile (/= ' ') b, C.dropWhile (/= ' ') b, C.takeWhileEnd isDigit b, C.dropWhileEnd isDigit b)
  print (C.break isDigit b, C.span (/= 'w') b, C.breakEnd (== 'o') b, C.spanEnd isDigit b)
  print (C.split 'o' b, C.splitWith isSpace b, B.split 2 w, B.splitWith odd w, B.split 1 B.empty)
  print (C.elemIndex 'o' b, C.elemIndexEnd 'o' b, C.elemIndices 'l' b, C.findIndex isDigit b, C.count 'l' b)
  print (C.foldr (:) [] b, C.foldl (flip (:)) [] b, C.foldl' (\n c -> n + fromEnum c) 0 b)
  print (C.filter isDigit b, C.partition isDigit b, C.find isDigit b, C.all isDigit b, C.any isDigit b)
  print (C.intercalate (C.pack ", ") [b, b], C.intersperse '-' b, C.replicate 3 'x', C.zip b b == zip (C.unpack b) (C.unpack b))
  print (C.breakSubstring (C.pack "wor") b, C.isInfixOf (C.pack "wor") b, C.stripPrefix (C.pack "hel") b, C.stripSuffix (C.pack "42") b, C.stripSuffix b w)
  print (B.sort w, B.group w, B.groupBy (<) w, B.inits w, B.tails w, B.transpose [w, b])
  print (B.mapAccumL (\a x -> (a + fromIntegral x, x * 2)) (0 :: Int) w, B.mapAccumR (\a x -> (a + fromIntegral x, x + fromIntegral a)) (0 :: Int) w)
  print (B.scanl (+) 1 w, B.scanr (+) 1 w, B.scanl1 (+) w, B.scanr1 (+) w)
  print (B.maximum w, B.minimum w, B.foldl1 (-) w, B.foldr1 (-) w, B.notElem 3 w)
  print (B.unfoldr (\n -> if n > 5 then Nothing else Just (n, n + 1)) 1, C.unfoldrN 3 (\c -> Just (c, succ c)) 'a')
  print (B.zipWith (+) w w, B.packZipWith (*) w w, B.unzip [(1,2),(3,4)], w B.!? 2, B.indexMaybe w 9)
  print (C.concatMap (\c -> C.pack [c, c]) (C.take 3 b), B.takeEnd 2 w, B.dropEnd 2 w, C.strip (C.pack "  a b "), B.copy w)
  let l = LC.pack "hello world 42"; lw = L.pack [1,2,3,2,1]
  print (l, LC.words l, LC.lines (LC.pack "a\nb\n\nc"), LC.unpack l, LC.length l, LC.map toUpper l)
  print (L.uncons lw, L.unsnoc lw, L.cons 9 lw, L.snoc lw 9, L.index lw 2, L.splitAt 2 lw, L.span (< 3) lw, L.break (> 2) lw)
  print (L.foldr (:) [] lw, L.foldl' (+) 0 lw, L.map (+ 1) lw, L.reverse lw, L.elem 3 lw, L.elemIndex 3 lw, L.last lw, L.init lw)
  print (L.split 2 lw, L.group lw, L.tails lw, L.intercalate (L.pack [0]) [lw, lw], L.concatMap (\x -> L.pack [x, x]) lw)
  print (LC.uncons l, LC.unsnoc l, LC.cons 'x' l, LC.head l, LC.last l, LC.break (== ' ') l, LC.readInt (LC.pack "12x"))
  print (L.concat [lw, lw], L.replicate 3 7, L.all (< 4) lw, L.zip lw lw, L.compareLength lw 5, LC.takeWhile (/= ' ') l, LC.foldr (:) "" l)
  LC.putStrLn l
  C.putStrLn (C.map toUpper b)
