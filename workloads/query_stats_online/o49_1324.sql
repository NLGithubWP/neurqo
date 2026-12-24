SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=2 AND u.CreationDate>='2013-05-23 08:41:06'::timestamp;
