SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=1 AND u.CreationDate>='2014-07-16 03:54:05'::timestamp;
