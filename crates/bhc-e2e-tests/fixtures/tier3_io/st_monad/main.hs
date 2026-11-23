-- The ST monad: runST with STRefs, stToIO, and unsafeInterleaveST.
import Control.Monad.ST
import Control.Monad.ST.Unsafe (unsafeInterleaveST, unsafeIOToST)
import Data.STRef

sumST :: [Int] -> Int
sumST xs = runST $ do
  ref <- newSTRef 0
  mapM_ (\x -> modifySTRef' ref (+ x)) xs
  readSTRef ref

fibST :: Int -> Integer
fibST n = runST $ do
  a <- newSTRef 0
  b <- newSTRef 1
  let loop 0 = readSTRef a
      loop k = do
        x <- readSTRef a
        y <- readSTRef b
        writeSTRef a y
        writeSTRef b $! x + y
        loop (k - 1)
  loop n

main :: IO ()
main = do
  print (sumST [1 .. 100])
  print (fibST 90)
  print (map sumST [[1, 2], [], [10]])
  c <- stToIO (newSTRef 'a' >>= \r -> modifySTRef r succ >> readSTRef r)
  print c
  print (runST (unsafeInterleaveST (return (length "lazy"))))
  print (runST (unsafeIOToST (return "io in st")))
